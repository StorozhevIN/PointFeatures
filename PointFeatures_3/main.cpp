#include <opencv2/core.hpp>
#include <opencv2/core/base.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/xfeatures2d.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

int main()
{
    setlocale(LC_ALL, "Russian");

    Mat src1;
    Mat src2;
    Mat desc1_surf;
    Mat desc2_surf;
    Mat desc1_sift;
    Mat desc2_sift;
    Mat desc1_brisk;
    Mat desc2_brisk;
    Mat imgWkey_surf;
    Mat imgWkey_sift;
    Mat imgWkey_brisk;

    VideoCapture cap("../../../../PointFeatures_3/test.avi");

    if (!cap.isOpened())
    {
        cerr << "Не удалось открыть видеофайл!" << endl;
        return -1;
    }

    Ptr<FeatureDetector> detector_surf = cv::xfeatures2d::SurfFeatureDetector::create();
    Ptr<FeatureDetector> detector_sift = cv::SIFT::create();
    Ptr<FeatureDetector> detector_brisk = BRISK::create();

    Ptr<DescriptorExtractor> extractor_surf = cv::xfeatures2d::SURF::create();
    Ptr<DescriptorExtractor> extractor_sift = cv::SIFT::create();
    Ptr<DescriptorExtractor> extractor_brisk = cv::BRISK::create();

    BFMatcher matcher_surf;
    BFMatcher matcher_sift;
    BFMatcher matcher_brisk;

    double rate = cap.get(CAP_PROP_FPS); // Частота кадров видео
    int delay = 5000 / rate; // Задержка для отображения кадров
    bool stop = false; // Флаг остановки

    if (!cap.read(src2)) // Чтение первого кадра
    {
        cerr << "Не удалось прочитать первый кадр!" << endl;
        return -1;
    }

    while (!stop)
    {
        if (!cap.read(src1)) // Чтение следующего кадра
        {
            break;
        }

        // Ключевые точки
        vector<KeyPoint> keys1_surf;
        vector<KeyPoint> keys2_surf;
        vector<KeyPoint> keys1_sift;
        vector<KeyPoint> keys2_sift;
        vector<KeyPoint> keys1_brisk;
        vector<KeyPoint> keys2_brisk;

        // Сопоставления
        vector<DMatch> goodmatch_surf;
        vector<vector<DMatch>> Allmatch_surf;
        vector<DMatch> goodmatch_sift;
        vector<vector<DMatch>> Allmatch_sift;
        vector<DMatch> goodmatch_brisk;
        vector<vector<DMatch>> Allmatch_brisk;

        // SURF
        detector_surf->detect(src1, keys1_surf);
        detector_surf->detect(src2, keys2_surf);

        extractor_surf->compute(src1, keys1_surf, desc1_surf);
        extractor_surf->compute(src2, keys2_surf, desc2_surf);

        matcher_surf.knnMatch(desc1_surf, desc2_surf, Allmatch_surf, 2);

        float lim_surf = 0.75; // Порог фильтрации для SURF

        for (auto item : Allmatch_surf)
        {
            if (item[0].distance < lim_surf * item[1].distance)
            {
                goodmatch_surf.push_back(item[0]);
            }
        }

        // Отображение результата
        drawMatches(src1, keys1_surf, src2, keys2_surf, goodmatch_surf, imgWkey_surf);

        // SIFT
        detector_sift->detect(src1, keys1_sift);
        detector_sift->detect(src2, keys2_sift);

        extractor_sift->compute(src1, keys1_sift, desc1_sift);
        extractor_sift->compute(src2, keys2_sift, desc2_sift);

        matcher_sift.knnMatch(desc1_sift, desc2_sift, Allmatch_sift, 2);

        float lim_sift = 0.75; // Порог фильтрации для SIFT

        for (auto item : Allmatch_sift)
        {
            if (item[0].distance < lim_sift * item[1].distance)
            {
                goodmatch_sift.push_back(item[0]);
            }
        }

        // Отображение результата
        drawMatches(src1, keys1_sift, src2, keys2_sift, goodmatch_sift, imgWkey_sift);

        // BRISK
        detector_brisk->detect(src1, keys1_brisk);
        detector_brisk->detect(src2, keys2_brisk);

        extractor_brisk->compute(src1, keys1_brisk, desc1_brisk);
        extractor_brisk->compute(src2, keys2_brisk, desc2_brisk);

        matcher_brisk.knnMatch(desc1_brisk, desc2_brisk, Allmatch_brisk, 2);

        float lim_brisk = 0.75; // Порог фильтрации для BRISK

        for (auto item : Allmatch_brisk)
        {
            if (item[0].distance < lim_brisk * item[1].distance)
            {
                goodmatch_brisk.push_back(item[0]);
            }
        }

        // Отображение результата
        drawMatches(src1, keys1_brisk, src2, keys2_brisk, goodmatch_brisk, imgWkey_brisk);

        imshow("SURF", imgWkey_surf);
        imshow("SIFT", imgWkey_sift);
        imshow("BRISK", imgWkey_brisk);

        int key = waitKey(delay);

        if (key == 27)
        {
            stop = true;
        }

        // Обновление предыдущего кадра
        src2 = src1.clone();
    }

    cv::waitKey();
    return 0;
}
