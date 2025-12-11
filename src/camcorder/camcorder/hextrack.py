#!/usr/bin/env python
import cv2
import time
import yaml
import ctypes
import argparse
import logging
import threading
import platform
import traceback
from pathlib import Path
from queue import Queue
import multiprocessing as mp
from collections import deque

import numpy as np

# Adjust these imports if your project structure is different
# Assuming these exist in your local project
from camcorder.util.defaults import *
from camcorder.util.utilities import buf_to_numpy, fmt_time
from camcorder.lib.grabber import Grabber
from camcorder.lib.writer import Writer
from camcorder.lib.tracker import Tracker

# shared buffer for transferring frames between threads/processes
SHARED_ARR = None


class HexTrack:
    def __init__(self, cfg, nodes, shared_arr):
        threading.current_thread().name = 'HexTrack'

        # Control events
        self.ev_stop = threading.Event()
        self.ev_recording = threading.Event()
        self.ev_tracking = threading.Event()
        self.ev_trial_active = threading.Event()
        self.t_phase = cv2.getTickCount()

        self._loop_times = deque(maxlen=30)

        # List of video sources
        self.cfg = cfg
        self.sources = cfg['frame_sources']

        # dummy
        self.denoising = False

        self.w = cfg['frame_width']
        self.h = cfg['frame_height'] + FRAME_METADATA_H
        self.c = cfg['frame_colors']

        # Shared array population
        with shared_arr.get_lock():
            self._shared_arr = shared_arr
            logging.debug('Grabber shared array: {}'.format(self._shared_arr))
            # Allocate space for ALL cameras vertically stacked
            self.frame = buf_to_numpy(self._shared_arr, shape=(self.h * len(self.sources), self.w, self.c))
        self.paused_frame = np.zeros_like(self.frame)

        # Allocate scrolling frame with node visits
        self.disp_frame = np.zeros((self.h * len(self.sources), self.w + NODE_FRAME_WIDTH, 3), dtype=np.uint8)
        self.disp_frame[:1] = NODE_FRAME_FG_INACTIVE

        # Frame queues for video file output
        self.queues = [Queue(maxsize=16) for _ in range(len(self.sources))]

        # Frame acquisition objects
        self.grabbers = [Grabber(cfg=self.cfg, source=self.sources[n], arr=self._shared_arr, out_queue=self.queues[n],
                                 trigger_event=self.ev_stop, idx=n) for n in range(len(self.sources))]

        # Video storage writers
        self.writers = [
            Writer(cfg=self.cfg, in_queue=self.queues[n], ev_alive=self.ev_stop, ev_recording=self.ev_recording,
                   ev_trial_active=self.ev_trial_active, idx=n) for n in range(len(self.sources))]

        # --- DUAL CAMERA CONFIG CHECK ---
        if len(nodes) < len(self.sources):
            logging.warning(f"Config Warning: You have {len(self.sources)} cameras but only {len(nodes)} node configs.")
            logging.warning(">> DUPLICATING the first node configuration for the second camera.")
            while len(nodes) < len(self.sources):
                nodes.append(nodes[0])
        # --------------------------------

        # Online tracker
        self.trackers = [
            Tracker(cfg=self.cfg, nodes=nodes[n], idx=n, path_logger=path_logger, node_logger=node_logger)
                   for n in range(len(self.sources))]

        # Start up threads/processes
        for n in range(len(self.sources)):
            self.grabbers[n].start()
            self.writers[n].start()

        cv2.namedWindow('HexTrack', cv2.WINDOW_AUTOSIZE)
        
        # Force a waitKey here to ensure window context is created on macOS
        cv2.waitKey(1)

        logging.info('HexTrack initialization done! Window should open now.')

        self.paused = False

    def loop(self):
        frame_idx = 0
        t0 = cv2.getTickCount()
        
        # Debug print to confirm loop entry
        logging.info("Starting main video loop...")

        while not self.ev_stop.is_set():
            # Improved safety check: identify WHICH grabber died
            for i, grabber in enumerate(self.grabbers):
                if not grabber.is_alive():
                    logging.critical(f"Grabber thread for Source {self.sources[i]} died unexpectedly. Stopping.")
                    self.stop()
                    break
            
            if self.ev_stop.is_set():
                break

            if self.paused:
                frame = self.paused_frame
            else:
                with self._shared_arr.get_lock():
                    frame = self.frame.copy()

                for tracker in self.trackers:
                    tracker.apply(frame)
                    tracker.annotate()

                frame_idx += 1
                delta = NODE_FRAME_STEP_SCROLL

                self.disp_frame[:, :self.w] = frame

                trial_active = self.ev_trial_active.is_set()
                fg_col = NODE_FRAME_FG_ACTIVE if trial_active else NODE_FRAME_FG_INACTIVE
                bg_col = NODE_FRAME_BG_ACTIVE if trial_active else NODE_FRAME_BG_INACTIVE

                self.disp_frame[delta:, self.w:] = self.disp_frame[:-delta, self.w:]
                self.disp_frame[:delta, self.w:] = bg_col

                self.disp_frame[:delta, self.w + NODE_FRAME_WIDTH - SYNC_FRAME_WIDTH:] = NODE_FRAME_BG_INACTIVE

                for tracker in self.trackers:
                    # Draw colored bands for detected LEDs
                    if tracker.led_state:
                        col = [25, 25, 25]
                        col[tracker.id + 1] = 127
                        # Offset calculation for multi-camera display
                        self.disp_frame[:delta, self.w + NODE_FRAME_WIDTH - SYNC_FRAME_WIDTH:] = \
                            self.disp_frame[:delta, self.w + NODE_FRAME_WIDTH - SYNC_FRAME_WIDTH:] + col

                    if not tracker.node_updated_presented:
                        tracker.node_updated_presented = True
                        if tracker.last_node is not None:
                            cv2.putText(self.disp_frame, '{: >2d}'.format(tracker.last_node),
                                        (self.w + (5 + tracker.id * 50), 20),
                                        FONT, NODE_FRAME_FONT_SIZE, fg_col, thickness=NODE_FRAME_FONT_WEIGHT)

                self.add_overlay(self.disp_frame, (cv2.getTickCount() - self.t_phase) / cv2.getTickFrequency())

            cv2.imshow('HexTrack', self.disp_frame)

            if self.denoising and ALLOW_DUMMY_PROCESSING:
                t = cv2.getTickCount()
                dn = cv2.fastNlMeansDenoisingColored(self.frame, None, 6, 6, 5, 15)
                logging.debug((cv2.getTickCount() - t) / cv2.getTickFrequency())
                cv2.imshow('denoised', dn)

            # Check for keypresses
            self.process_events()

            elapsed = ((cv2.getTickCount() - t0) / cv2.getTickFrequency()) * 1000
            self._loop_times.appendleft(elapsed)
            t0 = cv2.getTickCount()

    def add_overlay(self, frame, t):
        """Overlay of time passed in normal/recording mode with recording indicator"""
        t_str = fmt_time(t)
        ox, oy = 4, 4
        thickness = 1
        font_scale = 1.2

        ts, bl = cv2.getTextSize(t_str, FONT, font_scale, thickness + 2)

        if not self.ev_recording.is_set():
            bg, fg = (0, 0, 0), (255, 255, 255)
            radius = 0
        else:
            bg, fg = (255, 255, 255), (0, 0, 0)
            radius = 8

        cv2.rectangle(frame, (ox - thickness, frame.shape[0] - oy + thickness),
                      (ox + ts[0] + 2 * radius, frame.shape[0] - oy - ts[1] - thickness), bg, cv2.FILLED)

        cv2.putText(frame, t_str, (ox, frame.shape[0] - oy), FONT, font_scale, fg,
                    thickness, lineType=METADATA_LINE_TYPE)

        if self.ev_recording.is_set():
            cv2.circle(frame, (ox + ts[0] + radius, frame.shape[0] - ts[1] // 2 - oy), radius, (0, 0, 255), -1)

        if len(self._loop_times):
            fps_str = 'D={:.1f}fps'.format(1000 / (sum(self._loop_times) / len(self._loop_times)))
        else:
            fps_str = 'D=??.?fps'
        cv2.putText(frame, fps_str, (ox + 170, frame.shape[0] - oy - 1), FONT, 1.0, fg, lineType=METADATA_LINE_TYPE)

    def process_events(self):
        # Event loop call
        key = cv2.waitKey(25)

        # Process Keypress Events
        if key == ord('q'):
            self.stop()

        elif key == ord('r'):
            self.t_phase = cv2.getTickCount()
            if not self.ev_recording.is_set():
                self.ev_recording.set()
            else:
                self.ev_recording.clear()

        elif key == ord(' '):
            self.paused = not self.paused
            if self.paused:
                self.paused_frame = self.frame.copy()

        elif key == ord('d'):
            self.denoising = not self.denoising

        elif key == ord('m'):
            for tracker in self.trackers:
                tracker.has_mask = False

        elif key in [ord('t'), ord('b'), 85, 98, ord('.')]:
            if not self.ev_trial_active.is_set():
                self.ev_trial_active.set()
            else:
                self.ev_trial_active.clear()
            logging.info('Trial {}'.format(
                '++++++++ active ++++++++' if self.ev_trial_active.is_set() else '------- inactive -------'))

        # --- REMOVED FLAKY MACOS WINDOW CHECK ---
        # if cv2.getWindowProperty('HexTrack', cv2.WND_PROP_AUTOSIZE) < 1:
        #    self.stop()
        # ----------------------------------------

    def stop(self):
        self.ev_stop.set()
        logging.debug('Join request sent!')

        # Shut down Grabbers
        for grabber in self.grabbers:
            grabber.join()
        logging.debug('All Grabbers joined!')

        # Shut down Writers
        for writer in self.writers:
            writer.join()
        logging.debug('All Writers joined!')
        cv2.destroyAllWindows()
        raise SystemExit


if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument('-s', '--sources', nargs='*', help='List of sources to read from')
        parser.add_argument('-d', '--debug', action='store_true', help='Debug mode')
        parser.add_argument('-c', '--config', help='Configuration file')
        parser.add_argument('-n', '--nodes', help='Node location file')

        cli_args = parser.parse_args()

        output_path = Path.home() / 'hextrack_output'
        output_path.mkdir(parents=True, exist_ok=True)

        logfile_node = output_path / "{}_hextrack_log_node.txt".format(
            time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(time.time())))
        
        logfile_path = output_path / "{}_hextrack_log_path.txt".format(
            time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(time.time())))

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG if cli_args.debug else logging.INFO)
        formatter = logging.Formatter('%(asctime)s : %(levelname)s : [%(threadName)-9s] - %(message)s')

        fh_node = logging.FileHandler(str(logfile_node))
        fh_node.setFormatter(formatter)
        root_logger.addHandler(fh_node)

        fh_path = logging.FileHandler(str(logfile_path))
        fh_path.setFormatter(formatter)
        root_logger.addHandler(fh_path)

        node_logger = logging.getLogger('node_logger')
        node_logger.setLevel(logging.DEBUG if cli_args.debug else logging.INFO)
        node_logger.addHandler(fh_node)
        node_logger.propagate = False 

        path_logger = logging.getLogger('path_logger')
        path_logger.setLevel(logging.DEBUG if cli_args.debug else logging.INFO)
        path_logger.addHandler(fh_path)
        path_logger.propagate = False

        ch_root = logging.StreamHandler()
        ch_root.setLevel(logging.DEBUG if cli_args.debug else logging.INFO)
        ch_root.setFormatter(formatter)
        root_logger.addHandler(ch_root)

        ch_node = logging.StreamHandler()
        ch_node.setLevel(logging.DEBUG if cli_args.debug else logging.INFO)
        ch_node.setFormatter(formatter)
        node_logger.addHandler(ch_node)

        cfg_path = Path(__file__).parent / 'resources' / 'default_config.yml'

        if cli_args.config is not None:
            cfg_path = Path(cli_args.config)
            if not cfg_path.exists():
                raise FileNotFoundError('Config file not found!')

        with open(cfg_path, 'r') as cfg_f:
            cfg = yaml.load(cfg_f, Loader=yaml.FullLoader)

        # --- SOURCE SELECTION LOGIC ---
        if cli_args.sources is not None:
            if platform.system() == 'Darwin':
                cfg['frame_sources'] = [int(s) if s.isdigit() else s for s in cli_args.sources]
            else:
                cfg['frame_sources'] = cli_args.sources
        else:
            print(">> No source args provided. Defaulting to Dual Cameras [0, 1].")
            cfg['frame_sources'] = [0, 1]
        # -----------------------------

        # --- WARM UP CHECK ---
        for src in cfg['frame_sources']:
            logging.info(f"Pre-check: Attempting to connect to camera source {src}...")
            if isinstance(src, int):
                cap = cv2.VideoCapture(src)
                if not cap.isOpened():
                    logging.error(f"FATAL: Could not open camera {src}.")
                    raise SystemExit(f"Camera {src} init failed.")
                else:
                    ret, _ = cap.read()
                    cap.release()
                    logging.info(f"Pre-check: Camera {src} looks good.")
                    time.sleep(0.5) 
        
        logging.info("All cameras passed pre-check. Starting threads...")
        time.sleep(1.0) 
        # ---------------------

        cfg['outpath'] = output_path
        num_bytes = cfg['frame_width'] * (cfg['frame_height'] + FRAME_METADATA_H) * cfg['frame_colors'] * len(
            cfg['frame_sources'])
        SHARED_ARR = mp.Array(ctypes.c_ubyte, num_bytes)
        logging.debug('Created shared array: {}'.format(SHARED_ARR))

        nodes_path = Path(__file__).parent / 'resources' / 'default_nodes.yml'

        if cli_args.nodes is not None:
            nodes_path = Path(cli_args.nodes)
            if not nodes_path.exists():
                raise FileNotFoundError('Node file not found!')

        with open(nodes_path, 'r') as nf:
            nodes = yaml.load(nf, Loader=yaml.FullLoader)

        mp.freeze_support()

        ht = HexTrack(cfg=cfg, nodes=nodes['nodes'], shared_arr=SHARED_ARR)
        ht.loop()

    except Exception as e:
        print("\n!!! CRITICAL ERROR !!!")
        print(f"The program crashed: {e}")
        traceback.print_exc()
        print("!!!!!!!!!!!!!!!!!!!!!!\n")