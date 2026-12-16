%% Step 2: Full Hearing Aid DSP Pipeline with Acoustic Crosstalk & AFC
% Implements the complete closed-loop hearing aid signal processing chain
% using MATLAB Audio Toolbox & DSP System Toolbox:
%   1. Acoustic Crosstalk F(z) = feedbackGain * z^(-D) * H_fb(z)
%   2. Adaptive Feedback Cancellation (AFC): dsp.LMSFilter (Normalized LMS)
%   3. Low-Latency STFT Wiener Noise Reduction (NR)
%   4. 4-Band Linkwitz-Riley (LR4) Crossover Filter Bank (crossoverFilter)
%   5. Per-Band Wide Dynamic Range Compression (compressor x 4)
%   6. Audiogram Equalization (multibandParametricEQ)
%   7. Output Safety Limiter / AGCo (limiter)
%
% Supports either:
%   - 'file'     : Pre-recorded WAV input (safe for strong feedback testing)
%   - 'realtime' : Live headset microphone -> speaker streaming (Audio Toolbox)

function metrics = step2_hearing_aid_pipeline(mode, feedbackGain, enableAFC, enableNR)
    if nargin < 1 || isempty(mode), mode = 'file'; end
    if nargin < 2 || isempty(feedbackGain), feedbackGain = 0.65; end
    if nargin < 3 || isempty(enableAFC), enableAFC = true; end
    if nargin < 4 || isempty(enableNR), enableNR = true; end

    scriptDir = fileparts(mfilename('fullpath'));
    rootDir   = fileparts(scriptDir);
    defaultWav = fullfile(fileparts(rootDir), 'all', 'data', 'ABA', 'wav', 'arctic_a0001.wav');
    outDir    = fullfile(rootDir, 'outputs');
    if ~exist(outDir, 'dir'), mkdir(outDir); end

    % Use small frame size (< acoustic feedback delay D) for causal closed-loop operation
    frameSize = 32;

    if strcmpi(mode, 'realtime')
        fs = 16000;
        reader = audioDeviceReader('SampleRate', fs, 'SamplesPerFrame', frameSize);
        writer = audioDeviceWriter('SampleRate', fs);
        maxFrames = round(10 * fs / frameSize);
        fprintf('Running REAL-TIME Step 2 hearing aid pipeline for 10 s (fs=%d Hz)...\n', fs);
    else
        if ~exist(defaultWav, 'file')
            error('Input WAV file not found: %s', defaultWav);
        end
        reader = dsp.AudioFileReader(defaultWav, 'SamplesPerFrame', frameSize);
        fs = reader.SampleRate;
        outWav = fullfile(outDir, sprintf('matlab_step2_a%.2f_afc%d_nr%d.wav', ...
            feedbackGain, double(enableAFC), double(enableNR)));
        writer = dsp.AudioFileWriter(outWav, 'SampleRate', fs);
        maxFrames = inf;
        fprintf('Running FILE Step 2 hearing aid pipeline on %s (fs=%d Hz)...\n', defaultWav, fs);
    end

    % 1. Acoustic Crosstalk Model F(z)
    delayMs      = 3.0;
    delaySamples = max(frameSize + 1, round((delayMs / 1000) * fs));
    [bFb, aFb]   = butter(2, [800, min(4500, 0.45 * fs)] / (fs / 2), 'bandpass');
    fbFilterState = zeros(max(length(aFb), length(bFb)) - 1, 1);
    delayBuffer   = zeros(delaySamples, 1);
    delayIdx      = 1;

    % 2. Adaptive Feedback Canceller (Normalized LMS)
    afcLen = max(128, delaySamples + round(0.005 * fs));
    afc = dsp.LMSFilter( ...
        'Length', afcLen, ...
        'Method', 'Normalized LMS', ...
        'StepSize', 0.35, ...
        'LeakageFactor', 1 - 1e-5);
    yPrevFrame = zeros(frameSize, 1);

    % 3. Low-Latency STFT Wiener Noise Reduction State (hop = frameSize, nFft = 4*hop)
    nFft = 4 * frameSize;
    win  = sqrt(hann(nFft, 'periodic'));
    olaNorm = 2.0; % 75% overlap sqrt-Hann COLA factor
    nrInBuf  = zeros(nFft, 1);
    nrOlaBuf = zeros(nFft, 1);
    nBins    = nFft / 2 + 1;
    noisePsd = 1e-6 * ones(nBins, 1);
    prevGain = ones(nBins, 1);
    prevPostSnr = ones(nBins, 1);
    minGain  = 10^(-12 / 20);

    % 4. 4-Band Linkwitz-Riley Crossover (500, 1500, 3500 Hz)
    xover = crossoverFilter( ...
        'NumCrossovers', 3, ...
        'CrossoverFrequencies', [500, 1500, 3500], ...
        'CrossoverSlopes', [24, 24, 24], ...
        'SampleRate', fs);

    % 5. Per-Band WDRC Compressors (mild-to-moderate sloping SNHL)
    comp1 = compressor('Threshold', -35, 'Ratio', 1.5, 'KneeWidth', 6, ...
        'AttackTime', 0.008, 'ReleaseTime', 0.100, 'MakeUpGainMode', 'Property', ...
        'MakeUpGain', 4.0, 'SampleRate', fs);
    comp2 = compressor('Threshold', -38, 'Ratio', 1.8, 'KneeWidth', 6, ...
        'AttackTime', 0.006, 'ReleaseTime', 0.080, 'MakeUpGainMode', 'Property', ...
        'MakeUpGain', 7.0, 'SampleRate', fs);
    comp3 = compressor('Threshold', -42, 'Ratio', 2.2, 'KneeWidth', 6, ...
        'AttackTime', 0.004, 'ReleaseTime', 0.060, 'MakeUpGainMode', 'Property', ...
        'MakeUpGain', 10.0, 'SampleRate', fs);
    comp4 = compressor('Threshold', -45, 'Ratio', 2.5, 'KneeWidth', 6, ...
        'AttackTime', 0.003, 'ReleaseTime', 0.050, 'MakeUpGainMode', 'Property', ...
        'MakeUpGain', 12.0, 'SampleRate', fs);

    % 6. Audiogram Equalization (NAL-NL2 style high-frequency emphasis)
    eq = multibandParametricEQ( ...
        'NumEQBands', 4, ...
        'Frequencies', [500, 1000, 2000, 4000], ...
        'QualityFactors', [0.9, 1.0, 1.0, 1.0], ...
        'PeakGains', [0.0, 2.0, 5.0, 7.0], ...
        'SampleRate', fs);

    % 7. Output Safety Limiter (AGCo)
    agco = limiter( ...
        'Threshold', -3.0, ...
        'AttackTime', 0.001, ...
        'ReleaseTime', 0.040, ...
        'SampleRate', fs);

    sumSqIn = 0; sumSqOut = 0; sumSqFbTrue = 0; sumSqFbRes = 0;
    peakOut = 0; nSamples = 0; frameCount = 0;

    while frameCount < maxFrames
        if ~strcmpi(mode, 'realtime') && isDone(reader)
            break;
        end
        frameCount = frameCount + 1;

        x = reader();
        if size(x, 2) > 1
            x = mean(x, 2);
        end

        % Generate acoustic crosstalk frame fTrue from delayed receiver output
        yDelayed = zeros(frameSize, 1);
        for n = 1:frameSize
            yDelayed(n) = delayBuffer(delayIdx);
            delayIdx = delayIdx + 1;
            if delayIdx > delaySamples
                delayIdx = 1;
            end
        end
        [yFilt, fbFilterState] = filter(bFb, aFb, yDelayed, fbFilterState);
        fTrue = feedbackGain * yFilt;

        % Microphone sum
        micFrame = x + fTrue;

        % Adaptive Feedback Cancellation
        if enableAFC
            [fHat, errFrame] = afc(yPrevFrame, micFrame);
        else
            fHat = zeros(frameSize, 1);
            errFrame = micFrame;
        end

        % Spectral Noise Reduction (STFT OLA Wiener)
        if enableNR
            nrInBuf = [nrInBuf(frameSize+1:end); errFrame];
            spec = fft(nrInBuf .* win, nFft);
            specHalf = spec(1:nBins);
            magSq = abs(specHalf).^2;

            if frameCount <= 4
                noisePsd = 0.5 * noisePsd + 0.5 * max(magSq, 1e-8);
            else
                postRaw = magSq ./ (noisePsd + 1e-12);
                spp = min(max((postRaw - 1.5) / 3.0, 0), 1);
                effAlpha = 0.96 + 0.04 * spp;
                effAlpha(magSq < noisePsd) = 0.85;
                noisePsd = max(effAlpha .* noisePsd + (1 - effAlpha) .* magSq, 1e-10);
            end

            postSnr = magSq ./ (1.2 * noisePsd + 1e-12);
            priorSnr = 0.92 * (prevGain.^2) .* prevPostSnr + 0.08 * max(postSnr - 1.0, 0);
            wienerGain = priorSnr ./ (1.0 + priorSnr);
            targetGain = min(max(wienerGain, minGain), 1.0);
            gain = 0.6 * prevGain + 0.4 * targetGain;
            prevGain = gain;
            prevPostSnr = min(postSnr, 50.0);

            fullGain = [gain; flipud(gain(2:end-1))];
            enhanced = real(ifft(spec .* fullGain, nFft)) .* win / olaNorm;
            nrOlaBuf = nrOlaBuf + enhanced;
            uNr = nrOlaBuf(1:frameSize);
            nrOlaBuf = [nrOlaBuf(frameSize+1:end); zeros(frameSize, 1)];
        else
            uNr = errFrame;
        end

        % 4-Band LR4 Crossover -> Per-Band WDRC -> Sum -> Audiogram EQ -> AGCo Limiter
        [b1, b2, b3, b4] = xover(uNr);
        yBands = comp1(b1) + comp2(b2) + comp3(b3) + comp4(b4);
        yEq = eq(yBands);
        y = tanh(agco(yEq));

        writer(y);

        % Write y into circular crosstalk delay buffer (1-frame causal offset matched with yPrevFrame)
        writeIdx = delayIdx - frameSize;
        if writeIdx < 1, writeIdx = writeIdx + delaySamples; end
        for n = 1:frameSize
            delayBuffer(writeIdx) = y(n);
            writeIdx = writeIdx + 1;
            if writeIdx > delaySamples
                writeIdx = 1;
            end
        end
        yPrevFrame = y;

        sumSqIn = sumSqIn + sum(x.^2);
        sumSqOut = sumSqOut + sum(y.^2);
        sumSqFbTrue = sumSqFbTrue + sum(fTrue.^2);
        sumSqFbRes = sumSqFbRes + sum((fTrue - fHat).^2);
        peakOut = max(peakOut, max(abs(y)));
        nSamples = nSamples + length(x);
    end

    release(reader); release(writer); release(afc);
    release(xover); release(comp1); release(comp2); release(comp3); release(comp4);
    release(eq); release(agco);

    metrics.sampleRate = fs;
    metrics.samples = nSamples;
    metrics.rmsInDbfs = 20 * log10(sqrt(sumSqIn / max(1, nSamples)) + 1e-12);
    metrics.rmsOutDbfs = 20 * log10(sqrt(sumSqOut / max(1, nSamples)) + 1e-12);
    metrics.afcCancellationDb = 20 * log10((sqrt(sumSqFbTrue) + 1e-12) / (sqrt(sumSqFbRes) + 1e-12));
    metrics.peakOut = peakOut;

    fprintf('Done. RMS In: %.2f dBFS | RMS Out: %.2f dBFS | AFC Cancel: %.2f dB | Peak: %.4f\n', ...
        metrics.rmsInDbfs, metrics.rmsOutDbfs, metrics.afcCancellationDb, metrics.peakOut);
end
