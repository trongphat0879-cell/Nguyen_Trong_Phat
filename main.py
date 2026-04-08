import cv2 as cv
import easyocr

# Hàm cắt vùng biển số
def crop_plate(img, x, y, w, h, pad=10):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]

# Hàm xử lý ảnh biển số
def preprocess_plate(plate_img):
    h, w = plate_img.shape[:2]
    scale = 60.0 / h if h < 60 else 1.0
    resize = cv.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    gray = cv.cvtColor(resize, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    denoised = cv.fastNlMeansDenoising(binary, h=10)
    return denoised

# Khởi tạo OCR (đặt ngoài loop cho nhanh)
reader = easyocr.Reader(['en', 'vi'], gpu=False)

# Đọc video
cap = cv.VideoCapture('plate2.mp4')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = frame.copy()
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Nhị phân + khử nhiễu
    _, binary = cv.threshold(gray, 90, 255, cv.THRESH_BINARY)
    denoise = cv.GaussianBlur(binary, (5, 5), 0)

    # Tìm cạnh
    edges = cv.Canny(denoise, 20, 200)

    # Morphology
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

    # Tìm contour
    contours, _ = cv.findContours(closed.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    img_size = img.shape[0] * img.shape[1]

    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        aspect_ratio = w / h
        area_ratio = (w * h) / img_size

        # Điều kiện nhận diện biển số (đã nới rộng cho dễ bắt)
        if (1.5 < aspect_ratio < 6.5) and (0.003 < area_ratio < 0.2):

            # Vẽ khung
            cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Cắt biển số
            plate_img = crop_plate(frame, x, y, w, h)

            # Xử lý ảnh
            plate_ready = preprocess_plate(plate_img)

            # OCR đọc chữ
            result = reader.readtext(
                plate_ready,
                allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            )

            for (bbox, text, conf) in result:
                if conf > 0.4:  # lọc kết quả yếu
                    print("Biển số:", text, "| Độ tin cậy:", round(conf, 2))

                    # Hiển thị lên video
                    cv.putText(img, text, (x, y - 10),
                               cv.FONT_HERSHEY_SIMPLEX,
                               0.8, (0, 255, 0), 2)

    # Hiển thị video
    cv.imshow("Nhan dien bien so", img)

    # Nhấn ESC để thoát
    if cv.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv.destroyAllWindows()