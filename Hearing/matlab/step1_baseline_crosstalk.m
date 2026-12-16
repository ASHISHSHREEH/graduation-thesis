%% Step 1: Baseline Hearing Aid Input->Output Model with Acoustic Crosstalk
% Simulates a passthrough hearing aid (no DSP enhancement yet) with a
% delayed and filtered acoustic feedback loop F(z) = alpha * z^(-D) * H_fb(z)
% modeling microphone-to-speaker crosstalk.
%
% Supports either:
%   - 'file'     : Pre-recorded WAV input (safe for testing unstable feedback)
%   - 'realtime' : Live headset microphone -> speaker streaming (Audio Toolbox)

function metrics = step1_baseline_crosstalk(mode, forwardGain, feedbackGain)
    if nargin < 1 || isempty(mode), mode = 'file'; end
    if nargin < 2 || isempty(forwardGain), forwardGain = 1.0; end
    if nargin < 3 || isempty(feedbackGain), feedbackGain = 0.35; end

    % Paths & configuration
    scriptDir = fileparts(mfilename('fullpath'));
    rootDir   = fileparts(scriptDir);
    defaultWav = fullfile(fileparts(rootDir), 'all', 'data', 'ABA', 'wav', 'arctic_a0001.wav');
    outDir    = fullfile(rootDir, 'outputs');
    if ~exist(outDir, 'dir'), mkdir(outDir); end

    frameSize = 256;

    % Setup Audio Reader & Writer
    if strcmpi(mode, 'realtime')
        fs = 16000;
        reader = audioDeviceReader('SampleRate', fs, 'SamplesPerFrame', frameSize);
        writer = audioDeviceWriter('SampleRate', fs);
        maxFrames = round(10 * fs / frameSize); % 10 s live session
        fprintf('Running REAL-TIME baseline crosstalk loop for 10 s (fs=%d Hz)...\n', fs);
    else
        if ~exist(defaultWav, 'file')
            error('Input WAV file not found: %s', defaultWav);
        end
        reader = dsp.AudioFileReader(defaultWav, 'SamplesPerFrame', frameSize);
        fs = reader.SampleRate;
        outWav = fullfile(outDir, sprintf('matlab_baseline_G%.2f_a%.2f.wav', forwardGain, feedbackGain));
        writer = dsp.AudioFileWriter(outWav, 'SampleRate', fs);
        maxFrames = inf;
        fprintf('Running FILE baseline crosstalk loop on %s (fs=%d Hz)...\n', defaultWav, fs);
    end

    % Acoustic crosstalk model F(z) = feedbackGain * z^(-delaySamples) * H_fb(z)
    delayMs      = 3.0;
    delaySamples = max(1, round((delayMs / 1000) * fs));
    [bFb, aFb]   = butter(2, [800, min(4500, 0.45 * fs)] / (fs / 2), 'bandpass');
    fbFilterState = zeros(max(length(aFb), length(bFb)) - 1, 1);
    delayBuffer   = zeros(delaySamples, 1);
    delayIdx      = 1;

    % Accumulators for summary metrics
    sumSqIn  = 0;
    sumSqOut = 0;
    peakOut  = 0;
    nSamples = 0;
    frameCount = 0;

    while frameCount < maxFrames
        if ~strcmpi(mode, 'realtime') && isDone(reader)
            break;
        end
        frameCount = frameCount + 1;

        x = reader();
        if size(x, 2) > 1
            x = mean(x, 2); % Downmix to mono
        end

        y = zeros(size(x));
        for n = 1:length(x)
            % Read delayed output sample y(n - D)
            yDelayed = delayBuffer(delayIdx);

            % Pass through acoustic crosstalk filter H_fb(z)
            [yFiltered, fbFilterState] = filter(bFb, aFb, yDelayed, fbFilterState);
            fbSample = feedbackGain * yFiltered;

            % Microphone sum & forward gain with soft safety limiter
            micSum = x(n) + fbSample;
            yRaw   = forwardGain * micSum;
            y(n)   = tanh(yRaw); % Prevents unbounded blow-up in unstable regimes

            % Update circular delay buffer with current output y(n)
            delayBuffer(delayIdx) = y(n);
            delayIdx = delayIdx + 1;
            if delayIdx > delaySamples
                delayIdx = 1;
            end
        end

        writer(y);

        sumSqIn  = sumSqIn  + sum(x .^ 2);
        sumSqOut = sumSqOut + sum(y .^ 2);
        peakOut  = max(peakOut, max(abs(y)));
        nSamples = nSamples + length(x);
    end

    release(reader);
    release(writer);

    metrics.sampleRate   = fs;
    metrics.samples      = nSamples;
    metrics.rmsInDbfs    = 20 * log10(sqrt(sumSqIn / max(1, nSamples)) + 1e-12);
    metrics.rmsOutDbfs   = 20 * log10(sqrt(sumSqOut / max(1, nSamples)) + 1e-12);
    metrics.peakOut      = peakOut;
    metrics.delaySamples = delaySamples;

    fprintf('Done. RMS In: %.2f dBFS | RMS Out: %.2f dBFS | Peak Out: %.4f\n', ...
        metrics.rmsInDbfs, metrics.rmsOutDbfs, metrics.peakOut);
end
