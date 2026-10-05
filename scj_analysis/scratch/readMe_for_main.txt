# This is the structure of the CSV files that are being saved on running main.py FILE.

FRAME INFORMATION
│
├── frame_number
├── time_sec
└── face_detected

BREATHING ROI
│
├── breathing_count
├── breathing_mean_px
├── breathing_std_px
├── breathing_min_px
├── breathing_max_px
├── breathing_median_px
├── breathing_mean_temp
├── breathing_std_temp
├── breathing_min_temp
├── breathing_max_temp
├── breathing_median_temp
└── breathing_delta_temp_from_baseline

FOREHEAD ROI
│
├── forehead_count
├── forehead_mean_px
├── ...
└── forehead_delta_temp_from_baseline

CHEEK LEFT ROI
│
├── cheek_L_count
├── cheek_L_mean_px
├── ...
└── cheek_L_delta_temp_from_baseline

CHEEK RIGHT ROI
│
├── cheek_R_count
├── cheek_R_mean_px
├── ...
└── cheek_R_delta_temp_from_baseline

LEFT EYE ROI
│
├── eye_L_count
├── eye_L_mean_px
├── ...
└── eye_L_delta_temp_from_baseline

RIGHT EYE ROI
│
├── eye_R_count
├── eye_R_mean_px
├── ...
└── eye_R_delta_temp_from_baseline

NOSE ROI
│
├── nose_count
├── nose_mean_px
├── ...
└── nose_delta_temp_from_baseline