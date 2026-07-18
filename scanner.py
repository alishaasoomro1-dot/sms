import cv2
import numpy as np

# Read Image
image = cv2.imread("input/document.jpg")

if image is None:
    print("Image not found!")
    exit()

# Resize Image
image = cv2.resize(image, (800, 600))
original = image.copy()

# Convert to Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Gaussian Blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Edge Detection
edges = cv2.Canny(blur, 50, 150)

# Find Contours
contours, hierarchy = cv2.findContours(
    edges,
    cv2.RETR_LIST,
    cv2.CHAIN_APPROX_SIMPLE
)

# Sort contours by area
contours = sorted(contours, key=cv2.contourArea, reverse=True)

document = None

# Detect document with 4 corners
for contour in contours:
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

    if len(approx) == 4:
        document = approx
        break

if document is None:
    print("Document not detected!")
    exit()

# Draw detected contour
cv2.drawContours(image, [document], -1, (0, 255, 0), 3)


# Function to reorder points
def reorder(points):
    points = points.reshape((4, 2))
    new_points = np.zeros((4, 2), dtype=np.float32)

    add = points.sum(1)
    new_points[0] = points[np.argmin(add)]      # Top Left
    new_points[3] = points[np.argmax(add)]      # Bottom Right

    diff = np.diff(points, axis=1)
    new_points[1] = points[np.argmin(diff)]     # Top Right
    new_points[2] = points[np.argmax(diff)]     # Bottom Left

    return new_points


points = reorder(document)

width = 800
height = 600

destination = np.float32([
    [0, 0],
    [width, 0],
    [0, height],
    [width, height]
])

# Perspective Transform
matrix = cv2.getPerspectiveTransform(points, destination)
scanned = cv2.warpPerspective(original, matrix, (width, height))

# Convert scanned image to grayscale
scanned_gray = cv2.cvtColor(scanned, cv2.COLOR_BGR2GRAY)

# Apply Threshold for scanner effect
scanned_final = cv2.adaptiveThreshold(
    scanned_gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,
    2
)

# Save Output
cv2.imwrite("output/scanned_document.jpg", scanned_final)

print("Document scanned successfully!")

# Show Results
cv2.imshow("Original", original)
cv2.imshow("Edges", edges)
cv2.imshow("Detected Document", image)
cv2.imshow("Scanned Document", scanned_final)

cv2.waitKey(0)
cv2.destroyAllWindows()
