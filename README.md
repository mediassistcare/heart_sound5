# Heart Sound Analyzer

A web-based application that analyzes heart sound recordings using advanced signal processing and AI interpretation. This tool helps medical professionals, researchers, and students understand cardiac acoustics through detailed analysis and visualization.

## 🎯 What Does This Program Do?

The Heart Sound Analyzer takes an audio file of heart sounds and provides:
- **Heart rate calculation** - How fast the heart is beating
- **Beat detection** - Identifies individual heartbeats in the recording
- **Frequency analysis** - Breaks down the sound into different frequency components
- **Abnormality detection** - Flags potential cardiac issues
- **AI interpretation** - Professional clinical analysis using OpenAI

## 🔧 How It Works

### 1. Audio Processing
The program loads your audio file and:
- Converts it to a standard format (22,050 Hz sample rate)
- Removes noise and normalizes the volume
- Applies filters to focus on heart sound frequencies (20-2000 Hz)

### 2. Beat Detection
Using envelope detection:
```
Audio Signal → Filter → Envelope → Peak Detection → Heart Beats
```

**Example**: If the program detects beats at 0.84s, 1.42s, 2.65s, it calculates:
- Interval between beats: 1.42 - 0.84 = 0.58 seconds
- Heart rate: 60 ÷ 0.58 = 103 BPM

### 3. Frequency Analysis
The program analyzes different frequency bands:
- **S1/S2 sounds** (20-200 Hz): Normal heart sounds "lub-dub"
- **Murmur sounds** (200-1000 Hz): Abnormal whooshing sounds
- **High frequency** (1000-2000 Hz): Fine details and artifacts
- **Gallop sounds** (20-100 Hz): Extra heart sounds (S3/S4)

### 4. Abnormality Detection
The program flags issues like:
- **Bradycardia**: Heart rate < 60 BPM
- **Tachycardia**: Heart rate > 100 BPM
- **Murmurs**: Unusual sounds between heartbeats
- **Irregular rhythm**: Inconsistent timing between beats

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- Web browser (Chrome, Firefox, Safari)

### Installation
1. **Clone or download** the project files
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the application**:
   ```bash
   python app.py
   ```
4. **Open your browser** and go to: `http://localhost:5005`

### Optional: AI Analysis Setup
For AI-powered clinical interpretation:
1. Get an OpenAI API key from https://platform.openai.com
2. Create a `.env` file in the project folder:
   ```
   OPENAI_API_KEY=your_api_key_here
   SECRET_KEY=your_secret_key_here
   ```

## 📖 How to Use

### Step 1: Upload Audio File
1. Go to the web interface
2. **Drag and drop** or **click to browse** for your audio file
3. **Supported formats**: MP3, WAV, M4A (max 16MB)

### Step 2: Add Context (Optional)
Describe your audio recording to improve AI analysis:

**Examples of good context:**
- "Heart sounds from 65-year-old patient with chest pain"
- "Mitral area recording, suspected systolic murmur"
- "Lung sounds with wheezing, asthma patient"
- "Heart sounds recorded during exercise stress test"

### Step 3: Choose Analysis Options
- ✅ **Enable AI Interpretation** (if API key is configured)
- Click **"Analyze Heart Sound"**

### Step 4: View Results
The analysis provides several sections:

#### A. Key Metrics
```
Heart Rate: 72.5 BPM
Detected Beats: 12
Duration: 10.2s
Rhythm Variability: 0.085
```

#### B. Frequency Analysis
```
S1/S2 Energy: 65.3% (normal heart sounds)
Murmur Energy: 12.1% (possible murmur)
High Freq Energy: 8.7% (normal)
Gallop Energy: 5.2% (normal)
```

#### C. Beat Timeline
```
Beat #1 at 0.84s → Next beat at 1.42s → Interval: 584ms → Rate: 103 BPM
Beat #2 at 1.42s → Next beat at 2.65s → Interval: 1230ms → Rate: 49 BPM
```

#### D. Detected Abnormalities
```
⚠️ Possible Murmur - 12.1% (Severity: Medium)
⚠️ Mild Rhythm Variation - CV: 0.285 (Severity: Low)
```

#### E. AI Clinical Interpretation
Professional analysis including:
- Clinical assessment
- Likely conditions
- Key features explanation
- Recommendations
- Confidence level

## 📊 Understanding the Results

### Heart Rate Categories
- **Bradycardia**: < 60 BPM (too slow)
- **Normal**: 60-100 BPM
- **Tachycardia**: > 100 BPM (too fast)

### Rhythm Variability
- **Low (< 0.25)**: Regular, consistent rhythm
- **Medium (0.25-0.4)**: Some variation, possibly normal
- **High (> 0.4)**: Irregular rhythm, needs attention

### Frequency Energy Percentages
- **S1/S2 > 50%**: Normal heart sounds dominant
- **Murmur > 15%**: Significant murmur present
- **Gallop > 30%**: Possible S3/S4 gallop sounds

### Severity Levels
- 🟢 **Low**: Minor variations, usually normal
- 🟡 **Medium**: Noticeable abnormality, monitor closely
- 🔴 **High**: Significant abnormality, medical attention needed

## 📁 File Structure
```
flask_heart_analyzer/
├── app.py                 # Main application
├── requirements.txt       # Python dependencies
├── templates/            
│   ├── index.html        # Upload page
│   └── results.html      # Results page
├── static/               # CSS/JS files
├── uploads/              # Temporary file storage
└── .env                  # API keys (create this)
```

## 🔬 Technical Details

### Signal Processing Steps
1. **Audio Loading**: librosa library loads and resamples audio
2. **Normalization**: Scales amplitude to prevent clipping
3. **Filtering**: Butterworth bandpass filter (20-200 Hz for beats)
4. **Envelope Detection**: RMS envelope with 100ms window
5. **Peak Finding**: scipy.signal.find_peaks with adaptive threshold
6. **Spectral Analysis**: Welch's method for frequency analysis

### Key Libraries Used
- **Flask**: Web framework
- **librosa**: Audio processing
- **scipy**: Signal processing and peak detection
- **numpy**: Numerical computations
- **plotly**: Interactive visualizations
- **openai**: AI interpretation (optional)

## ⚠️ Important Limitations

1. **Not for Medical Diagnosis**: This tool is for research and educational purposes only
2. **Audio Quality Matters**: Poor recordings may give inaccurate results
3. **Environmental Noise**: Background sounds can interfere with analysis
4. **Recording Equipment**: Stethoscope quality affects results
5. **Professional Review**: Always consult healthcare professionals

## 🎵 Example Audio Files

Good recordings should have:
- **Clear heart sounds** without excessive background noise
- **Duration**: 5-30 seconds for reliable analysis
- **Sample rate**: At least 8 kHz (higher is better)
- **Volume**: Consistent, not too quiet or distorted

## 🔍 Troubleshooting

### "No beats detected"
- Check if audio contains actual heart sounds
- Ensure sufficient volume/amplitude
- Try a longer recording (> 5 seconds)

### "Analysis failed"
- Verify file format (MP3, WAV, M4A)
- Check file size (< 16MB)
- Ensure file is not corrupted

### "AI interpretation unavailable"
- Verify OpenAI API key in .env file
- Check internet connection
- Ensure API key has sufficient credits

## 📞 Support

For technical issues:
1. Check the browser console for error messages
2. Verify all dependencies are installed
3. Ensure Python version compatibility (3.8+)
4. Check file permissions for uploads/ directory

## 📄 License

This project is for educational and research purposes. Always consult qualified healthcare professionals for medical diagnosis and treatment decisions.

---

**Remember**: This analyzer is a tool to help understand heart sounds, not replace professional medical evaluation. Always seek qualified medical advice for health concerns.