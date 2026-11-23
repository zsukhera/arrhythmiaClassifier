# INT8 PTQ size (full_s0 model, 500 DS1 calibration beats)

| variant | params | int8 .tflite KB | activ peak KB | ops | INT8 = Keras argmax on DS2 subsample (%) |
|---|---|---|---|---|---|
| FZ_E80 | 1267 | 10.2 | 1.44 | 15 | 99.54 |
| K_XLW | 1619 | 10.5 | 3.00 | 15 | 99.43 |
| K_LW | 1619 | 10.5 | 3.00 | 15 | 99.40 |
| K_XL | 1619 | 10.5 | 1.50 | 15 | 99.12 |
| K_XW | 1267 | 10.2 | 2.88 | 15 | 99.45 |
