
import ffmpeg
from pathlib import Path

# Input MPG file
input_file = r"D:\Tihar_thermal_data_Input\Exported_Thermal_IRSoft_Alwar\101_HDRS_Thermal_31_39.mpg"

# Generate output MP4 path
input_path = Path(input_file)
output_file = str(input_path.with_suffix(".mp4"))

try:
    (
        ffmpeg
        .input(input_file)
        .output(
            output_file,
            vcodec="libx264",
            preset="medium",
            crf=18,
            acodec="aac",
            movflags="+faststart"
        )
        .overwrite_output()
        .run()
    )

    print("Conversion completed successfully!")
    print(f"Output video: {output_file}")

except ffmpeg.Error as e:
    print("Conversion failed!")
    print(e.stderr.decode("utf-8", errors="replace") if e.stderr else str(e))
