# Project Name

Real-Time ASL Fingerspelling Recognition on Edge Hardware (Raspberry Pi 4B)


## Quick Start

### 1. Create a Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv .venv
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
```

### 2. Install Dependencies

Install packages directly using the virtual environment's `pip` (no prior shell activation required):

**macOS / Linux:**
```bash
.venv/bin/pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\pip install -r requirements.txt
```

*(Optional)* If you prefer activating the virtual environment first:
```bash
# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 3. Run the Project Directly

Execute your module or entry-point script directly using the virtual environment's Python binary:

**macOS / Linux:**
```bash
.venv/bin/python 
# or for a script file:
python  blaze_detect_live_updated_opencv.py -b hand -t blaze_tflite -p tfl_hand_v0_10_lite --asl-model ./model.tflite --asl-hold 3 --asl-labels ./character_to_prediction_index.json
```

