#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <ctime>
#include <iomanip>
#include <algorithm>
#include <windows.h>
#include <atomic>
#include <thread>

using namespace cv;
using namespace cv::dnn;
using namespace std;

const int INPUT_SIZE = 416;
const int NUM_CLASSES = 8;
const int NUM_PREDICTIONS = 3549;

const float CONFIDENCE_THRESHOLD = 0.25f;
const float NMS_THRESHOLD = 0.45f;

const string MODEL_PATH =
    "training_runs/weapon8_targeted_v1/weights/best.onnx";

bool isWeaponClass(int id)
{
    return id == 0 || id == 1 || id == 2 ||
           id == 4 || id == 5;
}

string getCategory(int id)
{
    return isWeaponClass(id)
        ? "WEAPON"
        : "NON-WEAPON";
}

void saveHistory(const string& category, float confidence)
{
    ofstream file("detection_history.txt", ios::app);

    if (!file.is_open())
        return;

    time_t now = time(nullptr);
    tm* localTime = localtime(&now);

    if (localTime)
        file << put_time(localTime, "%Y-%m-%d %H:%M:%S");

    file << " | " << category
         << " | Confidence: "
         << fixed << setprecision(1)
         << confidence * 100.0f << "%\n";
}

int main()
{
    std::atomic<bool> alarmRunning{false};
    std::atomic<bool> weaponAlarmActive{false};
    std::thread alarmThread;

    try
    {
        cout << "Loading YOLOv8 ONNX model...\n";

        Net net = readNetFromONNX(MODEL_PATH);

        if (net.empty())
        {
            cerr << "ERROR: Could not load model.\n";
            return 1;
        }

        net.setPreferableBackend(DNN_BACKEND_OPENCV);
        net.setPreferableTarget(DNN_TARGET_CPU);

        cout << "Model loaded successfully!\n";

        VideoCapture camera(0, CAP_DSHOW);

        if (!camera.isOpened())
        {
            cerr << "ERROR: Could not open webcam.\n";
            return 1;
        }

        camera.set(CAP_PROP_FRAME_WIDTH, 640);
        camera.set(CAP_PROP_FRAME_HEIGHT, 480);

        cout << "Webcam started successfully!\n";
        cout << "Press Q to exit.\n";

        // Repeating alarm runs separately from webcam processing.
        alarmRunning = true;
        alarmThread = std::thread([&]() {
            while (alarmRunning)
            {
                if (weaponAlarmActive)
                {
                    Beep(1200, 300);
                    if (alarmRunning && weaponAlarmActive)
                        Sleep(150);
                }
                else
                {
                    Sleep(50);
                }
            }
        });

        Mat frame;

        bool previousWeaponDetected = false;
        bool previousDetected = false;

        while (true)
        {
            if (!camera.read(frame) || frame.empty())
            {
                cerr << "ERROR: Could not read webcam frame.\n";
                break;
            }

            // Resize while preserving aspect ratio (letterbox).
            float scale = min(
                static_cast<float>(INPUT_SIZE) / frame.cols,
                static_cast<float>(INPUT_SIZE) / frame.rows
            );

            int newWidth = static_cast<int>(round(frame.cols * scale));
            int newHeight = static_cast<int>(round(frame.rows * scale));

            Mat resized;
            resize(frame, resized, Size(newWidth, newHeight));

            int padX = (INPUT_SIZE - newWidth) / 2;
            int padY = (INPUT_SIZE - newHeight) / 2;

            Mat inputImage(
                INPUT_SIZE, INPUT_SIZE,
                CV_8UC3, Scalar(114, 114, 114)
            );

            resized.copyTo(inputImage(
                Rect(padX, padY, newWidth, newHeight)
            ));

            Mat blob = blobFromImage(
                inputImage,
                1.0 / 255.0,
                Size(INPUT_SIZE, INPUT_SIZE),
                Scalar(),
                true,
                false
            );

            net.setInput(blob);
            Mat output = net.forward();

            if (output.dims != 3 ||
                output.size[0] != 1 ||
                output.size[1] != 12 ||
                output.size[2] != NUM_PREDICTIONS)
            {
                cerr << "ERROR: Unexpected model output dimensions.\n";
                break;
            }

            Mat predictions(
                NUM_CLASSES + 4,
                NUM_PREDICTIONS,
                CV_32F,
                output.ptr<float>()
            );

            vector<Rect> boxes;
            vector<float> scores;
            vector<int> classIds;

            for (int i = 0; i < NUM_PREDICTIONS; i++)
            {
                float bestScore = 0.0f;
                int bestClass = -1;

                for (int c = 0; c < NUM_CLASSES; c++)
                {
                    float score = predictions.at<float>(4 + c, i);

                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestClass = c;
                    }
                }

                if (bestScore < CONFIDENCE_THRESHOLD || bestClass < 0)
                    continue;

                float cx = predictions.at<float>(0, i);
                float cy = predictions.at<float>(1, i);
                float w = predictions.at<float>(2, i);
                float h = predictions.at<float>(3, i);

                // Convert model coordinates back to original frame.
                int left = static_cast<int>(
                    (cx - w / 2.0f - padX) / scale
                );

                int top = static_cast<int>(
                    (cy - h / 2.0f - padY) / scale
                );

                int width = static_cast<int>(w / scale);
                int height = static_cast<int>(h / scale);

                Rect box(left, top, width, height);
                box &= Rect(0, 0, frame.cols, frame.rows);

                if (box.width <= 0 || box.height <= 0)
                    continue;

                boxes.push_back(box);
                scores.push_back(bestScore);
                classIds.push_back(bestClass);
            }

            // Apply non-maximum suppression separately per class.
            vector<int> kept;

            for (int c = 0; c < NUM_CLASSES; c++)
            {
                vector<Rect> classBoxes;
                vector<float> classScores;
                vector<int> originalIndices;

                for (size_t i = 0; i < boxes.size(); i++)
                {
                    if (classIds[i] == c)
                    {
                        classBoxes.push_back(boxes[i]);
                        classScores.push_back(scores[i]);
                        originalIndices.push_back(static_cast<int>(i));
                    }
                }

                vector<int> selected;

                NMSBoxes(
                    classBoxes,
                    classScores,
                    CONFIDENCE_THRESHOLD,
                    NMS_THRESHOLD,
                    selected
                );

                for (int index : selected)
                    kept.push_back(originalIndices[index]);
            }

            bool detected = !kept.empty();
            bool weaponDetected = false;

            for (int index : kept)
            {
                if (isWeaponClass(classIds[index]))
                {
                    weaponDetected = true;
                    break;
                }
            }

            // Activate or deactivate the repeating weapon alarm.
weaponAlarmActive = weaponDetected;

if (weaponDetected && !previousWeaponDetected)
{
static int debugFrameCounter = 0;
string debugFilename = "cpp_alert_" + to_string(++debugFrameCounter) + ".jpg";
imwrite(debugFilename, frame);
    cout << "\n========== WEAPON DEBUG ==========\n";

    for (int index : kept)
    {
        cout << "Class ID: " << classIds[index]
             << " | Confidence: "
             << scores[index] * 100 << "%\n";
    }

    cout << "==================================\n";
    cout << "WEAPON ALERT!\n";
}
            // Save detection history when detection first appears.
            if (detected && !previousDetected)
            {
                for (int index : kept)
                {
                    saveHistory(
                        getCategory(classIds[index]),
                        scores[index]
                    );
                }
            }

            previousDetected = detected;
            previousWeaponDetected = weaponDetected;

            // Draw detection boxes and generic category labels.
            for (int index : kept)
            {
                bool weapon = isWeaponClass(classIds[index]);

                Scalar boxColor = weapon
                    ? Scalar(0, 0, 255)
                    : Scalar(0, 200, 0);

                rectangle(frame, boxes[index], boxColor, 2);

                string label = getCategory(classIds[index]) + " " +
                    to_string(static_cast<int>(scores[index] * 100)) + "%";

                int labelY = max(boxes[index].y - 8, 20);

                putText(
                    frame,
                    label,
                    Point(boxes[index].x, labelY),
                    FONT_HERSHEY_SIMPLEX,
                    0.6,
                    boxColor,
                    2
                );
            }

            // Dashboard header.
            rectangle(
                frame,
                Point(0, 0),
                Point(frame.cols, 45),
                Scalar(35, 35, 35),
                FILLED
            );

            putText(
                frame,
                "YOLOv8 WEAPON DETECTION SYSTEM",
                Point(12, 30),
                FONT_HERSHEY_SIMPLEX,
                0.7,
                Scalar(255, 255, 255),
                2
            );

            // Detection status.
            Scalar statusColor;
            string status;

            if (weaponDetected)
            {
                statusColor = Scalar(0, 0, 220);
                status = "WEAPON DETECTED";
            }
            else if (detected)
            {
                statusColor = Scalar(0, 150, 0);
                status = "NON-WEAPON OBJECT";
            }
            else
            {
                statusColor = Scalar(0, 180, 0);
                status = "NO OBJECT DETECTED";
            }

            rectangle(
                frame,
                Point(10, 58),
                Point(300, 100),
                statusColor,
                FILLED
            );

            putText(
                frame,
                status,
                Point(20, 85),
                FONT_HERSHEY_SIMPLEX,
                0.65,
                Scalar(255, 255, 255),
                2
            );

            putText(
                frame,
                "Objects: " + to_string(kept.size()),
                Point(12, 128),
                FONT_HERSHEY_SIMPLEX,
                0.65,
                Scalar(255, 255, 255),
                2
            );

            putText(
                frame,
                "Press Q to Exit",
                Point(12, frame.rows - 15),
                FONT_HERSHEY_SIMPLEX,
                0.6,
                Scalar(255, 255, 255),
                2
            );

            imshow("Weapon Detection System", frame);

            int key = waitKey(1) & 0xFF;

            if (key == 'q' || key == 'Q' || key == 27)
                break;
        }

        // Stop the alarm safely before closing the application.
        weaponAlarmActive = false;
        alarmRunning = false;

        if (alarmThread.joinable())
            alarmThread.join();

        camera.release();
        destroyAllWindows();

        cout << "Weapon Detection System closed.\n";
    }
    catch (const cv::Exception& e)
    {
        weaponAlarmActive = false;
        alarmRunning = false;

        if (alarmThread.joinable())
            alarmThread.join();

        cerr << "OpenCV error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
