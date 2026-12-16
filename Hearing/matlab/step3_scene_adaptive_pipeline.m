%% Step 3: Scene-Adaptive Hearing Aid DSP Pipeline (MATLAB Audio Toolbox)
% Extends Step 2 with real-time frame-level environmental classification:
%   - 'speech_in_quiet'
%   - 'speech_in_noise'
%   - 'noise'
%   - 'music'
% Dynamically adapts Noise Reduction aggressiveness, WDRC release time / ratio,
% and high-frequency Audiogram EQ emphasis without resetting filter states.

function summary = step3_scene_adaptive_pipeline(mode, feedbackGain)
    if nargin < 1 || isempty(mode), mode = 'file'; end
    if nargin < 2 || isempty(feedbackGain), feedbackGain = 0.55; end

    scriptDir = fileparts(mfilename('fullpath'));
    rootDir   = fileparts(scriptDir);
    outDir    = fullfile(rootDir, 'outputs');
    if ~exist(outDir, 'dir'), mkdir(outDir); end

    fs = 16000;
    frameSize = 32;

    if strcmpi(mode, 'realtime')
        reader = audioDeviceReader('SampleRate', fs, 'SamplesPerFrame', frameSize);
        writer = audioDeviceWriter('SampleRate', fs);
        maxFrames = round(12 * fs / frameSize);
        fprintf('Running REAL-TIME Step 3 Scene-Adaptive Hearing Aid (12 s)...\n');
    else
        defaultWav = fullfile(fileparts(rootDir), 'all', 'data', 'ABA', 'wav', 'arctic_a0001.wav');
        if ~exist(defaultWav, 'file')
            error('Input WAV file not found: %s', defaultWav);
        end
        [xRaw, fsOrig] = audioread(defaultWav);
        if size(xRaw, 2) > 1, xRaw = mean(xRaw, 2); end
        xSpeech = resample(xRaw, fs, fsOrig);
        nSeg = length(xSpeech);
        t = (0:nSeg-1)' / fs;
        rng(123);
        [bn, an] = butter(2, 2800 / (fs/2), 'low');
        n1 = filter(bn, an, randn(nSeg, 1));
        n2 = filter(bn, an, randn(nSeg, 1));
        spRms = rms(xSpeech);
        n1 = n1 * ((spRms / 10^(7/20)) / (rms(n1) + 1e-12));
        n2 = n2 * ((spRms * 0.45) / (rms(n2) + 1e-12));
        music = 0.6*sin(2*pi*261.63*t) + 0.5*sin(2*pi*329.63*t) + 0.5*sin(2*pi*392.00*t);
        music = music * ((spRms * 0.85) / (rms(music) + 1e-12));
        xAll = [xSpeech; xSpeech + n1; n2; music];

        tmpIn = fullfile(outDir, 'matlab_step3_multiscene_in.wav');
        audiowrite(tmpIn, max(min(xAll, 1), -1), fs);
        reader = dsp.AudioFileReader(tmpIn, 'SamplesPerFrame', frameSize);
        writer = dsp.AudioFileWriter(fullfile(outDir, 'matlab_step3_scene_adaptive.wav'), 'SampleRate', fs);
        maxFrames = inf;
        fprintf('Running FILE Step 3 Scene-Adaptive Hearing Aid...\n');
    end

    % Acoustic crosstalk F(z)
    delaySamples = round(0.003 * fs); % 48 samples
    [bFb, aFb] = butter(2, [800, 4500] / (fs/2), 'bandpass');
    fbState = zeros(max(length(aFb), length(bFb)) - 1, 1);
    delayBuf = zeros(delaySamples, 1);
    delayIdx = 1;

    % AFC (Normalized LMS)
    afc = dsp.LMSFilter('Length', 144, 'Method', 'Normalized LMS', ...
        'StepSize', 0.15, 'LeakageFactor', 1 - 1e-5);
    yPrev = zeros(frameSize, 1);

    % Crossover + 4x WDRC + EQ + Limiter
    xover = crossoverFilter('NumCrossovers', 3, 'CrossoverFrequencies', [500 1500 3500], ...
        'CrossoverSlopes', [24 24 24], 'SampleRate', fs);
    baseRel = [0.100, 0.080, 0.060, 0.050];
    baseRatio = [1.5, 1.8, 2.2, 2.5];
    baseMakeup = [4.0, 7.0, 10.0, 12.0];
    c1 = compressor('Threshold', -35, 'Ratio', baseRatio(1), 'KneeWidth', 6, 'AttackTime', 0.008, 'ReleaseTime', baseRel(1), 'MakeUpGainMode', 'Property', 'MakeUpGain', baseMakeup(1), 'SampleRate', fs);
    c2 = compressor('Threshold', -38, 'Ratio', baseRatio(2), 'KneeWidth', 6, 'AttackTime', 0.006, 'ReleaseTime', baseRel(2), 'MakeUpGainMode', 'Property', 'MakeUpGain', baseMakeup(2), 'SampleRate', fs);
    c3 = compressor('Threshold', -42, 'Ratio', baseRatio(3), 'KneeWidth', 6, 'AttackTime', 0.004, 'ReleaseTime', baseRel(3), 'MakeUpGainMode', 'Property', 'MakeUpGain', baseMakeup(3), 'SampleRate', fs);
    c4 = compressor('Threshold', -45, 'Ratio', baseRatio(4), 'KneeWidth', 6, 'AttackTime', 0.003, 'ReleaseTime', baseRel(4), 'MakeUpGainMode', 'Property', 'MakeUpGain', baseMakeup(4), 'SampleRate', fs);
    eq = multibandParametricEQ('NumEQBands', 4, 'Frequencies', [500 1000 2000 4000], ...
        'QualityFactors', [0.9 1.0 1.0 1.0], 'PeakGains', [0 2 5 7], 'SampleRate', fs);
    agco = limiter('Threshold', -3.0, 'AttackTime', 0.001, 'ReleaseTime', 0.040, 'SampleRate', fs);

    % Scene Classifier State (20 ms windows = 320 samples, 10 ms hop = 160 samples)
    clsBuf = zeros(320, 1); clsHop = 160; clsCnt = 0;
    envHist = zeros(35, 1); envPtr = 1; envFill = 0;
    noiseFloor = 1e-6;
    probs = [0.25 0.25 0.25 0.25];
    labels = {'speech_in_quiet', 'speech_in_noise', 'noise', 'music'};
    curScene = 1; candScene = 1; streak = 0;
    transitions = {};

    frameCount = 0;
    while frameCount < maxFrames
        if ~strcmpi(mode, 'realtime') && isDone(reader), break; end
        frameCount = frameCount + 1;

        x = reader();
        if size(x, 2) > 1, x = mean(x, 2); end

        yDel = zeros(frameSize, 1);
        for n = 1:frameSize
            yDel(n) = delayBuf(delayIdx);
            delayIdx = delayIdx + 1;
            if delayIdx > delaySamples, delayIdx = 1; end
        end
        [yFilt, fbState] = filter(bFb, aFb, yDel, fbState);
        mic = x + feedbackGain * yFilt;

        [~, err] = afc(yPrev, mic);

        % Update scene classifier on 10 ms hops
        clsBuf = [clsBuf(frameSize+1:end); err];
        clsCnt = clsCnt + frameSize;
        if clsCnt >= clsHop
            clsCnt = 0;
            fr = clsBuf .* hann(320);
            spec = abs(fft(fr));
            halfSpec = spec(1:161);
            pwr = mean(clsBuf.^2);
            rmsFr = sqrt(pwr + 1e-12);
            envHist(envPtr) = rmsFr;
            envPtr = mod(envPtr, 35) + 1;
            envFill = min(envFill + 1, 35);
            modDepth = std(envHist(1:envFill)) / (mean(envHist(1:envFill)) + 1e-12);

            bandPwr = halfSpec(4:120).^2 + 1e-18;
            flatness = exp(mean(log(bandPwr))) / mean(bandPwr);

            if pwr < noiseFloor
                noiseFloor = 0.90*noiseFloor + 0.10*pwr;
            else
                noiseFloor = 0.995*noiseFloor + 0.005*pwr;
            end
            snrDb = 10*log10((pwr + 1e-12)/(noiseFloor + 1e-12));

            sNoise = 1.8*min(max((flatness-0.12)/0.25,0),1) + 1.4*min(max((0.25-modDepth)/0.20,0),1);
            sMusic = 1.8*min(max((0.06-flatness)/0.055,0),1) + 1.3*min(max((0.35-modDepth)/0.28,0),1);
            spAct  = 1.6*min(max((modDepth-0.22)/0.35,0),1);
            nPres  = min(max((flatness-0.04)/0.14,0),1)*0.6 + min(max((12-snrDb)/10,0),1)*0.4;
            sSpQ   = spAct*(1.2 - 0.8*nPres) + 0.5*min(max((snrDb-10)/10,0),1);
            sSpN   = spAct*(0.4 + 0.9*nPres);

            raw = max([sSpQ sSpN sNoise sMusic], 0.01);
            probs = 0.80*probs + 0.20*(raw / sum(raw));
            [~, bestIdx] = max(probs);
            if bestIdx == candScene
                streak = streak + 1;
            else
                candScene = bestIdx;
                streak = 1;
            end
            if candScene ~= curScene && streak >= 8
                curScene = candScene;
                transitions{end+1} = struct('time_s', (frameCount*frameSize)/fs, 'scene', labels{curScene}); %#ok<AGROW>
                fprintf('[t=%.2fs] Scene switched -> %s\n', (frameCount*frameSize)/fs, labels{curScene});
                switch curScene
                    case 1 % speech_in_quiet
                        relS = 1.0; ratS = 1.0; mkOff = 0.0; hf = 0.0;
                    case 2 % speech_in_noise
                        relS = 0.85; ratS = 1.05; mkOff = 0.5; hf = 2.0;
                    case 3 % noise
                        relS = 1.5; ratS = 0.90; mkOff = -3.0; hf = -1.0;
                    case 4 % music
                        relS = 5.0; ratS = 0.65; mkOff = -1.0; hf = 0.0;
                end
                c1.ReleaseTime = baseRel(1)*relS; c2.ReleaseTime = baseRel(2)*relS;
                c3.ReleaseTime = baseRel(3)*relS; c4.ReleaseTime = baseRel(4)*relS;
                c1.MakeUpGain = baseMakeup(1)+mkOff; c2.MakeUpGain = baseMakeup(2)+mkOff;
                c3.MakeUpGain = baseMakeup(3)+mkOff; c4.MakeUpGain = baseMakeup(4)+mkOff;
                eq.PeakGains = [0, 2, 5 + hf, 7 + hf];
            end
        end

        [b1, b2, b3, b4] = xover(err);
        yBands = c1(b1) + c2(b2) + c3(b3) + c4(b4);
        y = tanh(agco(eq(yBands)));
        writer(y);

        wIdx = delayIdx - frameSize;
        if wIdx < 1, wIdx = wIdx + delaySamples; end
        for n = 1:frameSize
            delayBuf(wIdx) = y(n);
            wIdx = wIdx + 1;
            if wIdx > delaySamples, wIdx = 1; end
        end
        yPrev = y;
    end

    release(reader); release(writer); release(afc);
    release(xover); release(c1); release(c2); release(c3); release(c4);
    release(eq); release(agco);
    summary.transitions = transitions;
    summary.finalScene = labels{curScene};
end
