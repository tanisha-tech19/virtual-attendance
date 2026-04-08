import cv2

# Image read
img = cv2.imread(r"c:\Users\Tanisha Sharma\OneDrive\Pictures\Camera Roll\WIN_20260406_23_19_01_Pro.jpg")

# Gray convert (Canny ke liye zaroori)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Canny edge detection
edges = cv2.Canny(gray, 100, 200)

# Display
cv2.imshow("Original", img)
cv2.imshow("Canny Edges", edges)

cv2.waitKey(0)
cv2.destroyAllWindows()