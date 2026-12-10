# vinyl-record-cleaner

## What it does

The goal of this project is to train a reinforcement learning model to try to denoise a noisy audio file by using a custom declicker and Wiener filter.

## Requirements

Run `pip install -r requirements.txt`

## Data

The music data is pulled from HuggingFace [FMA-SMALL](https://huggingface.co/datasets/benjamin-paine/free-music-archive-small). Run the following to download and split the data:
```
python -m src.data.download
python -m src.data.split
```
The record noise used to train the model comes from [this project](https://github.com/eloimoliner/denoising-historical-recordings) for restoring historic recordings. [Here](http://research.spa.aalto.fi/publications/papers/icassp22-denoising/media/datasets/Gramophone_Record_Noise_Dataset.zip) is the direct link to the noise download. To use the noise data, unzip it into `/data/raw/noise/`.

Once the noise data is downloaded, run `python split_noise.py`.


## Train it Yourself

To train the model execute `python -m scripts.train`

## Testing Testing One Two Three

To test it execute `python -m scripts.test`

## Results

Results are stored in `results/` and can be viewed from `notebooks/results.ipynb`

## Project Structure

- `src`: Where the actual code lives for the project.
    - `data`: data handling logic goes here.
        - `download.py` downloads from FMA into `data/raw`
        - `noise.py` takes in a waveform, adds recorded vinyl noise to it and generates noisy audio for training and testing.
        - `split.py` splits the data into training sets, validation sets, and test sets. This will need to taken in a list of song IDs from FMA and create three files (`train.txt`, `val.txt`, `test.txt`) that contain the song IDs for each set.
        - `spectrogram.py` that takes in a waveform and returns a spectrogram of that waveform.

    - `rl`: the actual NN/RL model lives here.
        - `policy.py`: implements a CNN that takes in a batch of spectrograms, outputs a vector of settings for a denoiser to apply
        - `reward.py`: takes in noisy waveform, restored, waveform, and clean waveform, outputs a score for reinforcement.
        - `train.py`: trains the model on noisy audio and returns a saved model checkpoint, a training log CSV, and the validation run reward.

    - `denoiser`: contains audio restoration algorithms
        - `apply.py`: maps the five actions selected by the policy to denoising settings and applies the declicker and Wiener filter to the waveform.
        - `gpu_declick.py`: implements click removal using batched processing.
        - `wiener_filter.py`: implements frequency-domain Wiener filtering using the noise profile and model-controlled settings.
    
    - `eval`: evaluation logic
        - `baselines.py`: defines the comparison of:
            1. no processing
            2. default denoising settings
            3. a combination of settings that work best for denoising on average (not completely necessary but would be nice to compare it with).
        - `best_settings_search.py`: searches for a fixed set of denoising parameters that maximizes average SI-SDR improvement on training examples.
        - `stats.py`: takes in results CSV and creates a summary of the model

- `scripts`: contains scripts used to prepare, train, test, and run the model.
    - `build_noise_profile.py`: generates an average frequency-domain noise profile from the training noise recordings and saves it to data/noise_profile.npy for use in the Wiener filter.
    - `train.py`: is the entry point for training the model.
    - `test.py`: evaluates the trained policy against the baseline methods.
    - `restore.py`: restores full audio recordings.
- `data`: stores the audio files from datasets (noise set and clean music set) (.gitignored).
- `notebooks`: contains notebooks to show the results of the model.
- `results`: stores the results of the model.
- `configs.yaml`: contains the default configuration for sample rates of audio, STFT settings, and other things that will need to be used in multiple places
