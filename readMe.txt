for calculate BPM from thermal video : get_RR2.py
for calcuate BPM with exit handling "q" : get_RR2_with_exitHandling.py


FOR CLIPPING: (can be used for both RGB and THERMAL videos)
 only for PASSIVE videos  "C:\Users\Akash Vishwakarma\Desktop\new_thermal\tihar\loading_vid.py"

1) HDRS Clipping - Go to FILE : "C:\Users\Akash Vishwakarma\Desktop\new_thermal\alwar_hti\Clipping_Video_Data\clipping_HDRS_17qs.py"
2) PASSIVE Clipping - Go to FILE : "C:\Users\Akash Vishwakarma\Desktop\new_thermal\alwar_hti\Clipping_Video_Data\clipping_PASSIVE_48qs.py"

3) Clipping HDRS from q. n1 to n2 : "C:\Users\Akash Vishwakarma\Desktop\new_thermal\alwar_hti\Clipping_Video_Data\clipping_HDRS_specific_clip.py"
4) Clipping PASSIVE from q. n1 to n2 : "C:\Users\Akash Vishwakarma\Desktop\new_thermal\alwar_hti\Clipping_Video_Data\clipping_PASSIVE_specific_clip.py"

FileName : utility_linear_mapping.py ----> It contains the code to get the temperature from pixel, extract min max temp from FILENAME 
FileName : utilities.py ----> It conatins the code for extraxting the ROIs Coordinates, that will be used by some othr DRIVER file.

Clipping HDRS Thermal Video into its corresponding 17 question wise video clips (by using subID_HDRS_markers.csv MARKER FILE)
Run this file = FileName : "C:\Users\Akash Vishwakarma\Desktop\new_thermal\alwar_hti\clipping_HDRS_17qs.py"


Bird's eye view

Original Frame (BGR)
        │
        ▼
Convert to Gray  ─────────────►  grey
        │                           │
        │                           ├── ROI temperature calculation
        │                           │
        ▼                           │
Enhance (Sharpen/CLAHE/etc.)
        │
        ▼
sharpened_grey_frame
        │
Convert to BGR
        ▼
MediaPipe FaceMesh
        │
        ▼
Landmark Coordinates
        │
        └──────────────► Use coordinates on ORIGINAL grey image

       
        