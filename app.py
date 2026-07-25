import cv2

from src.camera import Camera


def main():
    camera = Camera()

    while True:
        frame = camera.get_frame()

        if frame is None:
            break

        cv2.imshow("AI Sign Language Interpreter", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()