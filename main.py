import sounddevice as sd
from scipy.io import wavfile
import matplotlib.pyplot as plt
import numpy
from pathlib import Path

import struct, wave

SCRIPT_DIR = Path(__file__).resolve().parent

sample_rate = 48000 # 44100 was old standard for CDs, Nyquist theorem still applies (>40,000 Hz)
duration = 5  # measured in seconds

def createRecording():
    # Audio Settings:
    global sample_rate
    global duration

    print("Recording...")
    # Records audio as a numpy array!?
    INPUT_DEVICE = 9  # Microphone Array (Synaptics Audio), Windows WASAPI
    audio_data = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=2,
        device=INPUT_DEVICE,
    )

    sd.wait()  # Wait until recording is finished
    print("Recording finished!")

    # I will save the audio output as a .wav file
    pcm_data = numpy.clip(audio_data, -1.0, 1.0)
    pcm_data = (pcm_data * 32767).astype(numpy.int16)
    wavfile.write(SCRIPT_DIR / "environment.wav", sample_rate, pcm_data)
    print("Audio saved as 'environment.wav'")

# I encountered an error here. I recieved an error saying "Error reading WAV file: unknown format: 3". I think this is because the wav file is in float32 format, which is not supported by the wave module. I will need to convert the wav file to int16 format before reading it with the wave module. Will this have any effect on creating an inverse wave, 
#16-bit PCM WAV

def plotWave():
    sample_rate, data = wavfile.read(SCRIPT_DIR / "environment.wav")
    time = numpy.arange(len(data)) / sample_rate

    plt.figure(figsize=(10, 4))
    plt.plot(time, data, linewidth=0.5)
    plt.title('Audio Waveform')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def wavPlainText():
    
    try:
        with wave.open(str(SCRIPT_DIR / "environment.wav"), 'rb') as wav_file:
            frames = wav_file.readframes(wav_file.getnframes())
            fmt = "<" + str(wav_file.getnframes() * wav_file.getnchannels()) + "h"
            samples = struct.unpack(fmt, frames)

    except Exception as e:
        print(f"Error reading WAV file: {e}")
        return

    try: 
        with open(SCRIPT_DIR / "environment.txt", 'w') as txt_file:
            for sample in samples:
                txt_file.write(f"{sample}\n")
    except Exception as e:
        print(f"Error writing to text file: {e}")

def createMathInverseWave():
    original_sample_rate, audio_data = wavfile.read(SCRIPT_DIR / "environment.wav")
    if numpy.issubdtype(audio_data.dtype, numpy.integer):
        limits = numpy.iinfo(audio_data.dtype)
        inverse_data = numpy.clip(
            -audio_data.astype(numpy.int64),
            limits.min,
            limits.max,
        ).astype(audio_data.dtype)
    else:
        inverse_data = -audio_data

    wavfile.write(SCRIPT_DIR / "inverse.wav", original_sample_rate, inverse_data)

    with open(SCRIPT_DIR / "inverse.txt", "w", encoding="utf-8") as inverse_file:
        for sample in inverse_data.reshape(-1):
            inverse_file.write(f"{sample}\n")
#int(0) is 0, -0 is still 0, no errors in WAV
  
def combineWave():
    original_rate, original = wavfile.read(SCRIPT_DIR / "environment.wav")
    inverse_rate, inverse = wavfile.read(SCRIPT_DIR / "inverse.wav")
    if original_rate != inverse_rate:
        raise ValueError("The WAV files must have the same sample rate to combine.")
    if original.shape != inverse.shape:
        raise ValueError("The WAV files must have the same number of frames and channels to combine.")

    combined = original.astype(numpy.int32) + inverse.astype(numpy.int32)
    combined = numpy.clip(
        combined,
        numpy.iinfo(numpy.int16).min,
        numpy.iinfo(numpy.int16).max,
    ).astype(numpy.int16)
    wavfile.write(SCRIPT_DIR / "combined.wav", original_rate, combined)
    print("Combined audio saved as 'combined.wav'")

def playback():
    original_rate, original = wavfile.read(SCRIPT_DIR / "environment.wav")
    inverse_rate, inverse = wavfile.read(SCRIPT_DIR / "inverse.wav")
    combined_rate, combined = wavfile.read(SCRIPT_DIR / "combined.wav")

    if original_rate != inverse_rate:
        raise ValueError("The WAV files must have the same sample rate for playback.")
    if original.shape[0] != inverse.shape[0]:
        raise ValueError("The WAV files must have the same number of frames for playback.")

    original = original.astype(numpy.float32)
    inverse = inverse.astype(numpy.float32)

    combined = combined.astype(numpy.float32)

    if original.ndim == 2: #number of dimnesions of array
        original = original.mean(axis=1)
    if inverse.ndim == 2:
        inverse = inverse.mean(axis=1)
    if combined.ndim == 2:
        combined = combined.mean(axis=1)


    stereo_signal = numpy.column_stack((original, inverse)) / 32768.0 #converts raw 16 bit integer audio samples into normalised floating-point values between -1.0 and +1.0
    print("Playing environment on the left and inverse on the right...")
    sd.play(stereo_signal, samplerate=original_rate, device=8)
    sd.wait()
    
    print("Playing combined file now...")
    sd.play(combined / 32768.0, samplerate=combined_rate, device=8)
    sd.wait()


def main():
    createRecording()
    #if input("Do you want to save the audio samples as plain text? (y/n): ").lower() == 'y':
    #        wavPlainText()
    #        print("Audio samples saved as 'environment.txt'")
    wavPlainText()
    createMathInverseWave()
    combineWave()
    playback()
    plotWave()

    
main()
