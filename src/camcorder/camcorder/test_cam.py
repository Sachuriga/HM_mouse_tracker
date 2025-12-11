import cv2

def test_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"[-] Camera {index} failed to open.")
        return
    
    print(f"[+] Camera {index} opened successfully! Reading frame...")
    ret, frame = cap.read()
    
    if ret:
        print(f"[+] Frame read successfully from Camera {index}.")
        cv2.imshow(f"Camera {index} Test", frame)
        cv2.waitKey(2000) # Wait 2 seconds
        cv2.destroyAllWindows()
    else:
        print(f"[-] Camera {index} opened, but returned no frame (Is it busy?).")
    
    cap.release()

print("Testing Index 0 (Usually Built-in)...")
test_camera(0)
print("\nTesting Index 1 (Usually External/Logitech)...")
test_camera(1)