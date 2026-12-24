# Ski lift queue forecast

A webcam watches a ski lift. A vision model counts the people in line, and a second model predicts the queue up to 2 hours ahead.

[![Queue heatmap and forecast](media/forecast_90min.gif)](media/forecast_90min.mp4)

*Heatmap: people detected in the queue. Black: measured. Blue: predicted 1 h 30 before.*

## Results

**The model sees the next rush coming.** On this busy day, its forecast made 1 h 30 ahead is off by **27 people** on average, for a queue that swings from 40 to 225.

![Forecast against measured queue at six horizons](media/curves.png)

This is one of the best days of the test. Over all 76 weekend and holiday days, the model has a lower error than classic methods at every horizon:

![Average forecast error of five methods by horizon](media/comparison.png)

One hour ahead, the average error is **27 people**: 36% less than an average day, 16% less than autoregression and 11% less than linear regression. Each day is predicted using past days only. The highest peaks are still underestimated.

## How it works

![From the webcam image to the forecast](media/how_it_works.jpg)

- **Network:** a ResNet-18 fine-tuned on 24 images, with 3,150 heads marked by hand. It draws a heatmap that sums to the number of people.
- **Surface:** the area covered by people, corrected for distance and converted to a head count.
- **Forecast:** gradient boosting on the current count, its trend, the time and the type of day.

## Counting the crowd

![The same image counted by hand, by the network and by surface](media/two_methods.jpg)

Average error on images each method had not seen, for queues of 124 people on average:

![Counting error of four methods](media/counting.png)

"Pretrained detectors" are YOLO11 and APGCC combined, without any training on this camera.

## More videos

| 10 minutes ahead | 30 minutes ahead |
|---|---|
| [![10 minutes](media/forecast_10min.gif)](media/forecast_10min.mp4) | [![30 minutes](media/forecast_30min.gif)](media/forecast_30min.mp4) |
| **1 hour ahead** | **2 hours ahead** |
| [![1 hour](media/forecast_60min.gif)](media/forecast_60min.mp4) | [![2 hours](media/forecast_120min.gif)](media/forecast_120min.mp4) |

Click a clip to open the full video.

## Run it

```bash
pip install -r requirements.txt    # ffmpeg is also needed for the videos
python src/calibrate.py            # surface to people
python src/forecast.py             # train and test the forecast
python src/figures.py              # charts
python src/video.py                # videos
python src/heads.py test           # optional: retrain and test the network, about 30 min on CPU
```

## License

The code is under the [MIT License](LICENSE). It does not cover the webcam images from Sommet Saint-Sauveur, in `data/` and in the figures and videos of `media/`, which belong to their owner.
