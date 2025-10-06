#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    // Load blurred face image
    Mat img = imread("./images/face-8-DSC_6181.jpg");
    if (img.empty()) {
        cerr << "Error: Could not load image!" << endl;
        return -1;
    }

    // Load Haar Cascade for face detection
    CascadeClassifier faceCascade("haarcascade_frontalface_default.xml");
    if (faceCascade.empty()) {
        cerr << "Error: Could not load Haar cascade!" << endl;
        return -1;
    }

    // Detect faces
    vector<Rect> faces;
    faceCascade.detectMultiScale(img, faces, 1.1, 4, 0, Size(60, 60));

    if (faces.empty()) {
        cout << "No faces detected!" << endl;
    }

    // Enhance each face
    for (auto& face : faces) {
        Mat faceROI = img(face);

        Mat denoised, blurred, sharpened;
        // Reduce noise
        bilateralFilter(faceROI, denoised, 9, 75, 75);
        // Slight blur for edge enhancement
        GaussianBlur(denoised, blurred, Size(0, 0), 3);
        // Sharpen image
        addWeighted(denoised, 1.5, blurred, -0.5, 0, sharpened);

        // Put the enhanced face back into the image
        sharpened.copyTo(img(face));
    }

    // Show result
    imshow("Enhanced Face", img);
    waitKey(0);

    // Save result
    imwrite("enhanced_face_output.jpg", img);

    cout << "Enhanced image saved as 'enhanced_face_output.jpg'" << endl;
    return 0;
}
