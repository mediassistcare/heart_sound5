from flask import Flask, render_template, request, send_file, flash, redirect, url_for, send_from_directory
import librosa
import numpy as np
import scipy.signal
import os
import json
import tempfile
import plotly.graph_objects as go
import plotly.utils
from datetime import datetime
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import uuid

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'your-secret-key-here')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['HEART_SOUNDS_FOLDER'] = 'heart_sounds'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['HEART_SOUNDS_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'm4a'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_heart_sound_files():
    """Get list of heart sound files from the heart_sounds folder"""
    heart_sounds = []
    if os.path.exists(app.config['HEART_SOUNDS_FOLDER']):
        for filename in os.listdir(app.config['HEART_SOUNDS_FOLDER']):
            if allowed_file(filename):
                # Create a display name by cleaning up the filename
                display_name = filename.replace('.mp3', '').replace('.wav', '').replace('.m4a', '')
                display_name = display_name.replace('-', ' ').replace('_', ' ')
                # Capitalize words
                display_name = ' '.join(word.capitalize() for word in display_name.split())
                
                heart_sounds.append({
                    'filename': filename,
                    'display_name': display_name,
                    'description': get_file_description(filename)
                })
    return sorted(heart_sounds, key=lambda x: x['display_name'])

def get_file_description(filename):
    """Get description for heart sound files based on filename"""
    descriptions = {
        'Normal-sounds': 'Normal healthy heart sounds with clear S1 and S2',
        'ASD': 'Atrial Septal Defect - hole in the wall between the upper chambers',
        'VSD': 'Ventricular Septal Defect - hole in the wall between the lower chambers',
        'PDA': 'Patent Ductus Arteriosus - continuous murmur',
        'Pulmonary-stenosis': 'Narrowing of the pulmonary valve',
        'Aortic-stenosis': 'Narrowing of the aortic valve',
        'Bicuspid-aortic-valve': 'Aortic valve with two leaflets instead of three',
        'Innocent-murmur': 'Benign heart murmur, typically in children',
        'adultCASE': 'Adult cardiac case study'
    }
    
    for key, desc in descriptions.items():
        if key.lower() in filename.lower():
            return desc
    return 'Heart sound recording for analysis'

class HeartSoundAnalyzer:
    def __init__(self):
        self.api_key = os.getenv('OPENAI_API_KEY')
        self.model = os.getenv('MODEL', 'gpt-4o-mini')  # Fixed model name
        self.client = None

    def _convert_to_json_serializable(self, obj):
        """Convert numpy types to JSON-serializable types"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_to_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        else:
            return obj

    def analyze_heart_sound_features(self, audio_file_path):
        """Comprehensive heart sound analysis"""
        try:
            # Load audio with specific parameters for heart sounds
            y, sr = librosa.load(audio_file_path, sr=22050)  # Standard sample rate
            duration = len(y) / sr

            # Normalize audio
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y))

            # Basic properties
            rms_energy = np.sqrt(np.mean(y**2))
            peak_amplitude = np.max(np.abs(y))

            # Frequency analysis using power spectral density
            f, Pxx = scipy.signal.welch(y, sr, nperseg=1024)
            
            # Filter to relevant frequencies (0-2000 Hz for heart sounds)
            freq_mask = f <= 2000
            freqs = f[freq_mask]
            magnitudes = Pxx[freq_mask]

            # Heart sound frequency bands
            s1_s2_mask = (freqs >= 20) & (freqs <= 200)  # S1/S2 sounds
            murmur_mask = (freqs >= 200) & (freqs <= 1000)  # Murmurs
            high_freq_mask = (freqs >= 1000) & (freqs <= 2000)  # High frequency
            gallop_mask = (freqs >= 20) & (freqs <= 100)  # S3/S4 gallops

            total_energy = np.sum(magnitudes)
            s1_s2_energy = np.sum(magnitudes[s1_s2_mask]) / total_energy if total_energy > 0 else 0
            murmur_energy = np.sum(magnitudes[murmur_mask]) / total_energy if total_energy > 0 else 0
            high_freq_energy = np.sum(magnitudes[high_freq_mask]) / total_energy if total_energy > 0 else 0
            gallop_energy = np.sum(magnitudes[gallop_mask]) / total_energy if total_energy > 0 else 0

            # Heart rate estimation using envelope detection
            # Apply bandpass filter for heart sounds (20-200 Hz)
            nyquist = sr / 2
            low = 20 / nyquist
            high = min(200 / nyquist, 0.95)  # Ensure it's below Nyquist
            
            try:
                b, a = scipy.signal.butter(4, [low, high], btype='band')
                filtered_audio = scipy.signal.filtfilt(b, a, y)
            except:
                # If filtering fails, use original audio
                filtered_audio = y

            # Simple envelope using moving RMS
            window_size = int(sr * 0.1)  # 100ms window
            envelope = []
            for i in range(len(filtered_audio)):
                start = max(0, i - window_size//2)
                end = min(len(filtered_audio), i + window_size//2)
                rms_val = np.sqrt(np.mean(filtered_audio[start:end]**2))
                envelope.append(rms_val)
            
            envelope = np.array(envelope)
            
            # Smooth the envelope
            if len(envelope) > 5:
                envelope_smooth = scipy.signal.savgol_filter(envelope, 
                                                           min(51, len(envelope)//2*2+1), 3)
            else:
                envelope_smooth = envelope

            # Find heart beats
            if np.std(envelope_smooth) > 0:
                # Use adaptive threshold
                mean_env = np.mean(envelope_smooth)
                std_env = np.std(envelope_smooth)
                beat_threshold = mean_env + 1.0 * std_env
                
                # Find peaks
                min_distance = int(sr * 0.3)  # Minimum 300ms between beats
                beat_peaks, _ = scipy.signal.find_peaks(envelope_smooth, 
                                                       height=beat_threshold,
                                                       distance=min_distance)
            else:
                beat_peaks = np.array([])
                beat_threshold = 0

            # Calculate heart rate and rhythm
            if len(beat_peaks) > 1:
                beat_intervals = np.diff(beat_peaks) / sr
                heart_rate = 60 / np.mean(beat_intervals)
                rhythm_variability = np.std(beat_intervals) / np.mean(beat_intervals)
            else:
                heart_rate = 0
                rhythm_variability = 0

            # Spectral features
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0])
            spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0])
            spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0])

            # Find dominant frequencies
            if len(magnitudes) > 0:
                peak_indices = scipy.signal.find_peaks(magnitudes, height=np.max(magnitudes)*0.1)[0]
                dominant_freqs = freqs[peak_indices][:15] if len(peak_indices) > 0 else []
            else:
                dominant_freqs = []

            # Harmonic analysis for murmur detection
            try:
                harmonic, percussive = librosa.effects.hpss(y)
                harmonic_ratio = np.sum(harmonic**2) / (np.sum(y**2) + 1e-10)
            except:
                harmonic_ratio = 0.0

            # Prepare time axis for envelope
            time_axis = np.arange(len(envelope_smooth)) / sr
            
            # Prepare waveform data (downsample for visualization if needed)
            waveform_samples = len(y)
            max_waveform_samples = 10000  # Increased for better resolution
            
            if waveform_samples > max_waveform_samples:
                # Downsample the waveform for display
                downsample_factor = max(1, waveform_samples // max_waveform_samples)
                waveform_audio = y[::downsample_factor]
                waveform_time = np.arange(len(waveform_audio)) * downsample_factor / sr
            else:
                waveform_audio = y
                waveform_time = np.arange(len(y)) / sr
            
            # Don't amplify - use original normalized data for better visualization
            print(f"Waveform prepared: {len(waveform_audio)} samples, range: {np.min(waveform_audio):.6f} to {np.max(waveform_audio):.6f}")
            print(f"Time range: {np.min(waveform_time):.3f} to {np.max(waveform_time):.3f} seconds")

            # Create results dictionary
            results = {
                'basic_properties': {
                    'duration_seconds': float(duration),
                    'sample_rate': int(sr),
                    'rms_energy': float(rms_energy),
                    'peak_amplitude': float(peak_amplitude)
                },
                'cardiac_metrics': {
                    'estimated_heart_rate': float(heart_rate),
                    'detected_beats': int(len(beat_peaks)),
                    'rhythm_variability': float(rhythm_variability),
                    'beat_peaks': [int(peak) for peak in beat_peaks]
                },
                'frequency_analysis': {
                    's1_s2_energy_ratio': float(s1_s2_energy),
                    'murmur_energy_ratio': float(murmur_energy),
                    'high_freq_energy_ratio': float(high_freq_energy),
                    'gallop_energy_ratio': float(gallop_energy),
                    'harmonic_ratio': float(harmonic_ratio),
                    'dominant_frequencies': [float(f) for f in dominant_freqs]
                },
                'spectral_features': {
                    'spectral_centroid': float(spectral_centroid),
                    'spectral_bandwidth': float(spectral_bandwidth),
                    'spectral_rolloff': float(spectral_rolloff)
                },
                'raw_data': {
                    'frequencies': [float(f) for f in freqs],
                    'magnitudes': [float(m) for m in magnitudes],
                    'envelope': [float(e) for e in envelope_smooth],
                    'audio_samples': [float(s) for s in y[:min(1000, len(y))]],
                    'time_axis': [float(t) for t in time_axis],
                    'beat_threshold': float(beat_threshold),
                    'waveform_audio': [float(w) for w in waveform_audio],
                    'waveform_time': [float(t) for t in waveform_time]
                },
                'abnormality_indicators': self._detect_abnormalities(
                    heart_rate, murmur_energy, s1_s2_energy, spectral_centroid, 
                    rhythm_variability, harmonic_ratio, gallop_energy
                )
            }

            # Ensure all values are JSON serializable
            return self._convert_to_json_serializable(results)

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f"Analysis failed: {str(e)}"}

    def _detect_abnormalities(self, heart_rate, murmur_energy, s1_s2_energy, 
                            spectral_centroid, rhythm_variability, harmonic_ratio, gallop_energy):
        """Detect cardiac abnormalities with severity levels"""
        abnormalities = []

        # Heart rate abnormalities
        if 0 < heart_rate < 50:
            abnormalities.append({"type": "Severe Bradycardia", "severity": "High", "value": f"{heart_rate:.1f} BPM"})
        elif 50 <= heart_rate < 60:
            abnormalities.append({"type": "Mild Bradycardia", "severity": "Medium", "value": f"{heart_rate:.1f} BPM"})
        elif heart_rate > 120:
            abnormalities.append({"type": "Severe Tachycardia", "severity": "High", "value": f"{heart_rate:.1f} BPM"})
        elif heart_rate > 100:
            abnormalities.append({"type": "Mild Tachycardia", "severity": "Medium", "value": f"{heart_rate:.1f} BPM"})

        # Murmur detection
        if murmur_energy > 0.25:
            abnormalities.append({"type": "Significant Murmur", "severity": "High", "value": f"{murmur_energy*100:.1f}%"})
        elif murmur_energy > 0.15:
            abnormalities.append({"type": "Possible Murmur", "severity": "Medium", "value": f"{murmur_energy*100:.1f}%"})

        # Heart sound intensity
        if s1_s2_energy < 0.2:
            abnormalities.append({"type": "Weak Heart Sounds", "severity": "Medium", "value": f"{s1_s2_energy*100:.1f}%"})

        # Rhythm irregularities
        if rhythm_variability > 0.4:
            abnormalities.append({"type": "Irregular Rhythm", "severity": "High", "value": f"CV: {rhythm_variability:.3f}"})
        elif rhythm_variability > 0.25:
            abnormalities.append({"type": "Mild Rhythm Variation", "severity": "Low", "value": f"CV: {rhythm_variability:.3f}"})

        # Spectral abnormalities
        if spectral_centroid > 600:
            abnormalities.append({"type": "High-Pitched Sounds", "severity": "Medium", "value": f"{spectral_centroid:.0f} Hz"})
        elif spectral_centroid < 150:
            abnormalities.append({"type": "Very Low-Pitched Sounds", "severity": "Medium", "value": f"{spectral_centroid:.0f} Hz"})

        # Gallop sounds (S3/S4)
        if gallop_energy > 0.4:
            abnormalities.append({"type": "Possible Gallop Rhythm", "severity": "Medium", "value": f"{gallop_energy*100:.1f}%"})

        # Harmonic content (musical murmurs)
        if harmonic_ratio > 0.8:
            abnormalities.append({"type": "Musical Quality (Wheeze-like)", "severity": "Medium", "value": f"{harmonic_ratio*100:.1f}%"})

        return abnormalities

    def analyze_with_openai(self, analysis_results, audio_context):
        """Get clinical interpretation from OpenAI"""
        if not self.api_key:
            return "OpenAI API key not found in environment variables"

        try:
            # Lazy import OpenAI to avoid hard dependency
            import openai
            if not self.client:
                self.client = openai.OpenAI(api_key=self.api_key)

            # Prepare analysis summary for OpenAI
            basic = analysis_results.get('basic_properties', {})
            cardiac = analysis_results.get('cardiac_metrics', {})
            freq = analysis_results.get('frequency_analysis', {})
            spectral = analysis_results.get('spectral_features', {})
            abnormalities = analysis_results.get('abnormality_indicators', [])

            abnormality_text = "\n".join([f"- {ab['type']}: {ab['value']} (Severity: {ab['severity']})" 
                                         for ab in abnormalities]) if abnormalities else "None detected"

            prompt = f"""
As an expert cardiologist, analyze this heart sound recording data:

BASIC PROPERTIES:
- Duration: {basic.get('duration_seconds')} seconds
- RMS Energy: {basic.get('rms_energy')}
- Peak Amplitude: {basic.get('peak_amplitude')}

CARDIAC METRICS:
- Heart Rate: {cardiac.get('estimated_heart_rate')} BPM
- Detected Beats: {cardiac.get('detected_beats')}
- Rhythm Variability: {cardiac.get('rhythm_variability')}

FREQUENCY ANALYSIS:
- S1/S2 Energy: {freq.get('s1_s2_energy_ratio', 0)*100:.1f}%
- Murmur Energy: {freq.get('murmur_energy_ratio', 0)*100:.1f}%
- High Frequency Energy: {freq.get('high_freq_energy_ratio', 0)*100:.1f}%
- Gallop Energy: {freq.get('gallop_energy_ratio', 0)*100:.1f}%
- Harmonic Ratio: {freq.get('harmonic_ratio', 0)*100:.1f}%

SPECTRAL FEATURES:
- Spectral Centroid: {spectral.get('spectral_centroid')} Hz
- Spectral Bandwidth: {spectral.get('spectral_bandwidth')} Hz

DETECTED ABNORMALITIES:
{abnormality_text}

AUDIO CONTEXT:
{audio_context}

Please provide:
1. **Clinical Assessment**: Overall interpretation of findings
2. **Likely Conditions**: Possible cardiac conditions based on the analysis
3. **Key Features**: Most significant acoustic features and their clinical meaning
4. **Recommendations**: Suggested follow-up or additional testing
5. **Confidence Level**: How confident you are in this assessment (Low/Medium/High)

Format your response clearly with the requested sections.
"""

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert cardiologist specializing in cardiac auscultation. Provide detailed, accurate clinical interpretations based on heart sound analysis data. Be specific about acoustic features and their clinical significance."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=2000,
                temperature=0.2
            )

            return response.choices[0].message.content

        except Exception as e:
            error_msg = f"OpenAI analysis failed: {str(e)}"
            print(f"Debug - OpenAI Error: {error_msg}")
            return error_msg

# Initialize analyzer
analyzer = HeartSoundAnalyzer()

def create_waveform_plot(waveform_time, waveform_audio, beat_peaks, sample_rate):
    """Create time series waveform plot of heart sound with beats"""
    try:
        # Convert to numpy arrays and validate
        time_data = np.array(waveform_time, dtype=float)
        audio_data = np.array(waveform_audio, dtype=float)
        beat_indices = np.array(beat_peaks, dtype=int)
        
        print(f"Plot data: time={len(time_data)}, audio={len(audio_data)}, beats={len(beat_indices)}")
        
        if len(time_data) == 0 or len(audio_data) == 0:
            return create_empty_plot("No audio data available")
        
        if len(time_data) != len(audio_data):
            return create_empty_plot(f"Data mismatch: time={len(time_data)}, audio={len(audio_data)}")
        
        # Create basic waveform plot
        fig = go.Figure()
        
        # Add waveform trace
        fig.add_trace(go.Scatter(
            x=time_data,
            y=audio_data,
            mode='lines',
            name='Waveform',
            line=dict(color='steelblue', width=1),
            hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.6f}<extra></extra>'
        ))
        
        # Add beat markers if we have beats
        if len(beat_indices) > 0:
            # Convert beat indices to time
            beat_times = beat_indices.astype(float) / sample_rate
            
            # Only show beats that are within our time range
            valid_beats = beat_times <= np.max(time_data)
            valid_beat_times = beat_times[valid_beats]
            
            if len(valid_beat_times) > 0:
                # Get amplitude values at beat times
                beat_amplitudes = np.interp(valid_beat_times, time_data, audio_data)
                
                fig.add_trace(go.Scatter(
                    x=valid_beat_times,
                    y=beat_amplitudes,
                    mode='markers',
                    name=f'Beats ({len(valid_beat_times)})',
                    marker=dict(
                        color='red',
                        size=8,
                        symbol='circle',
                        line=dict(width=2, color='white')
                    ),
                    hovertemplate='Beat at: %{x:.3f}s<br>Amplitude: %{y:.6f}<extra></extra>'
                ))
                print(f"Added {len(valid_beat_times)} beat markers")
        
        # Configure layout
        fig.update_layout(
            title="Heart Sound Waveform with Detected Beats",
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
            template="plotly_white",
            height=450,
            showlegend=True,
            hovermode='x unified'
        )
        
        print("Waveform plot created successfully")
        return fig
        
    except Exception as e:
        print(f"Error creating waveform plot: {e}")
        return create_empty_plot(f"Plot error: {str(e)}")

def create_empty_plot(message):
    """Create an empty plot with a message"""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14)
    )
    fig.update_layout(
        template="plotly_white",
        height=450,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )
    return fig

def create_frequency_plot(frequencies, magnitudes):
    """Create frequency spectrum plot"""
    frequencies = np.array(frequencies)
    magnitudes = np.array(magnitudes)
    
    # Ensure we have valid data
    if len(frequencies) == 0 or len(magnitudes) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No frequency data available", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False)
        return fig
    
    # Filter to heart sound range and ensure positive values
    valid_mask = (frequencies >= 0) & (frequencies <= 2000) & (magnitudes > 0)
    if not np.any(valid_mask):
        fig = go.Figure()
        fig.add_annotation(text="No valid frequency data in range", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False)
        return fig
    
    freq_filtered = frequencies[valid_mask]
    mag_filtered = magnitudes[valid_mask]
    
    # Apply square root for better visualization of power spectral density
    mag_display = np.sqrt(mag_filtered)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=freq_filtered,
        y=mag_display,
        mode='lines',
        name='Power Spectrum',
        line=dict(color='#2E86C1', width=2),
        fill='tozeroy',
        fillcolor='rgba(46, 134, 193, 0.3)'
    ))

    # Add frequency band annotations
    max_mag = np.max(mag_display) if len(mag_display) > 0 else 1
    
    fig.add_vrect(x0=20, x1=200, fillcolor="rgba(40, 167, 69, 0.15)", 
                  annotation_text="S1/S2", annotation_position="top left")
    fig.add_vrect(x0=200, x1=1000, fillcolor="rgba(220, 53, 69, 0.15)",
                  annotation_text="Murmur", annotation_position="top left")
    fig.add_vrect(x0=1000, x1=2000, fillcolor="rgba(255, 193, 7, 0.15)",
                  annotation_text="High Freq", annotation_position="top left")

    fig.update_layout(
        title="Heart Sound Frequency Spectrum",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Power Spectral Density",
        template="plotly_white",
        height=400,
        xaxis=dict(range=[0, 2000]),
        yaxis=dict(range=[0, max_mag * 1.1]),
        showlegend=False
    )

    return fig

def create_envelope_plot(time_axis, envelope, beat_peaks, sample_rate):
    """Create envelope and beat detection plot"""
    time_axis = np.array(time_axis)
    envelope = np.array(envelope)
    
    if len(time_axis) == 0 or len(envelope) == 0:
        # Create empty plot
        fig = go.Figure()
        fig.add_annotation(text="No envelope data available", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False)
        return fig
    
    fig = go.Figure()

    # Ensure envelope has variation - if it's all zeros or constant, there's an issue
    if np.std(envelope) < 1e-10:
        # Create a message about flat envelope
        fig.add_annotation(text="Heart sound envelope is flat - check audio file", 
                          xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False)
        return fig

    # Plot envelope
    fig.add_trace(go.Scatter(
        x=time_axis,
        y=envelope,
        mode='lines',
        name='Heart Sound Envelope',
        line=dict(color='#3498DB', width=2),
        fill='tozeroy',
        fillcolor='rgba(52, 152, 219, 0.2)'
    ))

    # Mark detected beats
    if len(beat_peaks) > 0:
        # Convert beat peak indices to time
        beat_times = np.array(beat_peaks) / sample_rate
        
        # Filter beat times to be within the time axis range
        max_time = np.max(time_axis) if len(time_axis) > 0 else 0
        valid_beat_mask = beat_times <= max_time
        valid_beat_times = beat_times[valid_beat_mask]
        
        if len(valid_beat_times) > 0:
            # Interpolate envelope values at beat times
            beat_amplitudes = np.interp(valid_beat_times, time_axis, envelope)
            
            fig.add_trace(go.Scatter(
                x=valid_beat_times,
                y=beat_amplitudes,
                mode='markers',
                name=f'Detected Beats ({len(valid_beat_times)})',
                marker=dict(
                    color='#E74C3C', 
                    size=10, 
                    symbol='circle',
                    line=dict(width=2, color='white')
                )
            ))

    # Add threshold line for reference
    if len(envelope) > 0:
        threshold = np.mean(envelope) + 1.5 * np.std(envelope)
        if threshold > np.min(envelope):  # Only show if meaningful
            fig.add_hline(
                y=threshold, 
                line_dash="dash", 
                line_color="rgba(255, 99, 71, 0.7)",
                annotation_text="Beat Detection Threshold",
                annotation_position="bottom right"
            )

    fig.update_layout(
        title={
            'text': "Heart Sound Envelope and Beat Detection",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16}
        },
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_white",
        height=400,
        xaxis=dict(
            gridcolor='rgba(128, 128, 128, 0.2)'
        ),
        yaxis=dict(
            gridcolor='rgba(128, 128, 128, 0.2)'
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    return fig

@app.route('/')
def index():
    """Main page"""
    api_key_available = analyzer.api_key is not None
    heart_sound_files = get_heart_sound_files()
    return render_template('index.html', 
                         api_key_available=api_key_available,
                         heart_sound_files=heart_sound_files)

@app.route('/heart_sounds/<filename>')
def serve_heart_sound(filename):
    """Serve heart sound files"""
    return send_from_directory(app.config['HEART_SOUNDS_FOLDER'], filename)

@app.route('/analyze_sample', methods=['POST'])
def analyze_sample():
    """Analyze a sample heart sound from dropdown"""
    selected_file = request.form.get('sample_file')
    if not selected_file:
        flash('No sample file selected')
        return redirect(url_for('index'))
    
    # Verify file exists in heart_sounds folder
    filepath = os.path.join(app.config['HEART_SOUNDS_FOLDER'], selected_file)
    if not os.path.exists(filepath):
        flash('Selected sample file not found')
        return redirect(url_for('index'))
    
    # Get analysis options and audio context
    use_openai = request.form.get('use_openai') == 'on'
    audio_context = request.form.get('audio_context', '').strip()
    
    try:
        # Analyze the audio
        analysis_results = analyzer.analyze_heart_sound_features(filepath)
        
        if 'error' in analysis_results:
            flash(f'Analysis failed: {analysis_results["error"]}')
            return redirect(url_for('index'))
        
        # Get AI interpretation if requested
        openai_analysis = None
        if use_openai and analyzer.api_key:
            openai_analysis = analyzer.analyze_with_openai(analysis_results, audio_context)
        
        return render_template('results.html', 
                             filename=selected_file,
                             analysis_results=analysis_results,
                             openai_analysis=openai_analysis,
                             audio_context=audio_context,
                             use_openai=use_openai,
                             is_sample=True,
                             audio_url=f'/heart_sounds/{selected_file}')
                             
    except Exception as e:
        flash(f'Analysis failed: {str(e)}')
        return redirect(url_for('index'))

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and analysis"""
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected')
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        unique_filename = str(uuid.uuid4()) + '_' + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        # Get analysis options and audio context
        use_openai = request.form.get('use_openai') == 'on'
        audio_context = request.form.get('audio_context', '').strip()
        
        try:
            # Analyze the audio
            analysis_results = analyzer.analyze_heart_sound_features(filepath)
            
            if 'error' in analysis_results:
                flash(f'Analysis failed: {analysis_results["error"]}')
                return redirect(url_for('index'))
            
            # Get AI interpretation if requested
            openai_analysis = None
            if use_openai and analyzer.api_key:
                openai_analysis = analyzer.analyze_with_openai(analysis_results, audio_context)
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return render_template('results.html', 
                                 filename=filename,
                                 analysis_results=analysis_results,
                                 openai_analysis=openai_analysis,
                                 audio_context=audio_context,
                                 use_openai=use_openai)
                                 
        except Exception as e:
            # Clean up uploaded file
            if os.path.exists(filepath):
                os.remove(filepath)
            flash(f'Analysis failed: {str(e)}')
            return redirect(url_for('index'))
    
    else:
        flash('Invalid file type. Please upload MP3, WAV, or M4A files.')
        return redirect(url_for('index'))

@app.route('/download_report', methods=['POST'])
def download_report():
    """Download analysis report as JSON"""
    data = request.get_json()
    
    export_data = {
        'filename': data.get('filename'),
        'analysis_timestamp': datetime.now().isoformat(),
        'analysis_results': data.get('analysis_results'),
        'openai_interpretation': data.get('openai_interpretation')
    }
    
    # Remove raw_data for export (too large)
    if 'raw_data' in export_data['analysis_results']:
        del export_data['analysis_results']['raw_data']
    
    # Create temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp_file:
        json.dump(export_data, tmp_file, indent=2)
        tmp_filepath = tmp_file.name
    
    filename = f"heart_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    return send_file(tmp_filepath, 
                     as_attachment=True, 
                     download_name=filename,
                     mimetype='application/json')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005)
