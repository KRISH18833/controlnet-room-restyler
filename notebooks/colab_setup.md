# Google Colab Setup & Baseline Run

Follow these steps in order in a new Google Colab notebook:

## 1. Open Colab and Enable T4 GPU
1. Go to [Google Colab](https://colab.research.google.com/) and create a **New notebook**.
2. In the top menu, select **Runtime > Change runtime type**.
3. Under **Hardware accelerator**, select **T4 GPU**, then click **Save**.

## 2. Clone the Repository
Run the following in a code cell (replace `<YOUR_USERNAME>` with your GitHub username or repo URL):

```python
!git clone https://github.com/<YOUR_USERNAME>/controlnet-room-restyler.git
%cd controlnet-room-restyler
```

## 3. Install Dependencies
Run the following in the next cell:

```python
!pip install -r requirements.txt
```

## 4. Run the Baseline Script
Run the baseline text-to-image script (optionally pass a custom prompt as an argument):

```python
!python src/baseline.py
```

## 5. Display the Generated Image
Display `outputs/baseline_text2img.png` inside the notebook:

```python
from IPython.display import Image, display
display(Image("outputs/baseline_text2img.png"))
```
