%% Build Baseline Hearing Aid Simulink Model (.slx)
% Programmatically creates 'hearing_aid_baseline.slx' implementing Step 1:
%   Input -> Sum (mic + crosstalk) -> Forward Gain -> Soft Limiter -> Output
%   Feedback Branch: Delay -> Discrete Filter (bandpass) -> Feedback Gain
%
% Requirements: MATLAB, Simulink, DSP System Toolbox, Audio Toolbox.
% Usage:
%   cd('D:\My projects\thesis\Hearing\matlab');
%   build_baseline_simulink_model();

function modelPath = build_baseline_simulink_model(useRealtimeAudio)
    if nargin < 1, useRealtimeAudio = false; end

    scriptDir = fileparts(mfilename('fullpath'));
    rootDir   = fileparts(scriptDir);
    modelName = 'hearing_aid_baseline';
    modelPath = fullfile(scriptDir, [modelName '.slx']);

    if bdIsLoaded(modelName)
        close_system(modelName, 0);
    end

    fs = 16000;
    frameSize = 256;
    delaySamples = round(0.003 * fs); % 3 ms acoustic feedback delay
    [bFb, aFb] = butter(2, [800, 4500] / (fs / 2), 'bandpass');

    new_system(modelName);
    open_system(modelName);

    % Configure fixed-step discrete solver for sample-accurate closed-loop feedback
    set_param(modelName, ...
        'SolverType', 'Fixed-step', ...
        'Solver', 'FixedStepDiscrete', ...
        'FixedStep', num2str(1 / fs), ...
        'StopTime', '10');

    % 1. Source block (File or Real-time Microphone) -> Unbuffer to sample-based
    if useRealtimeAudio
        add_block('audiosources/Audio Device Reader', [modelName '/InputSource'], ...
            'SampleRate', num2str(fs), ...
            'SamplesPerFrame', num2str(frameSize), ...
            'Position', [30, 80, 130, 130]);
    else
        defaultWav = fullfile(fileparts(rootDir), 'all', 'data', 'ABA', 'wav', 'arctic_a0001.wav');
        add_block('dspsrcs4/From Multimedia File', [modelName '/InputSource'], ...
            'inputFilename', defaultWav, ...
            'outputSamplesPerFrame', num2str(frameSize), ...
            'audioDatatype', 'double', ...
            'Position', [30, 80, 150, 130]);
    end

    add_block('dspbuff3/Unbuffer', [modelName '/Unbuffer'], ...
        'Position', [185, 85, 235, 125]);

    % 2. Forward Path: Sum -> Forward Gain -> Soft Limiter (tanh) -> Buffer -> Output
    add_block('simulink/Math Operations/Sum', [modelName '/MicSum'], ...
        'Inputs', '++', ...
        'Position', [290, 90, 320, 120]);

    add_block('simulink/Math Operations/Gain', [modelName '/ForwardGain'], ...
        'Gain', '1.0', ...
        'Position', [370, 90, 420, 120]);

    add_block('simulink/Math Operations/Trigonometric Function', [modelName '/SafetyLimiter'], ...
        'Operator', 'tanh', ...
        'Position', [470, 90, 510, 120]);

    add_block('dspbuff3/Buffer', [modelName '/Buffer'], ...
        'N', num2str(frameSize), ...
        'Position', [560, 85, 610, 125]);

    if useRealtimeAudio
        add_block('audiosinks/Audio Device Writer', [modelName '/AudioOut'], ...
            'SampleRate', num2str(fs), ...
            'Position', [660, 80, 760, 130]);
    else
        outWav = fullfile(rootDir, 'outputs', 'simulink_baseline_out.wav');
        add_block('dspsnks4/To Multimedia File', [modelName '/AudioOut'], ...
            'outputFilename', outWav, ...
            'Position', [660, 80, 780, 130]);
    end

    % 3. Crosstalk Feedback Branch: Delay -> Discrete Filter -> Feedback Gain
    add_block('simulink/Discrete/Delay', [modelName '/CrosstalkDelay'], ...
        'DelayLength', num2str(delaySamples), ...
        'Position', [450, 210, 500, 250]);

    add_block('simulink/Discrete/Discrete Filter', [modelName '/CrosstalkFilter'], ...
        'Numerator', mat2str(bFb, 6), ...
        'Denominator', mat2str(aFb, 6), ...
        'Position', [340, 210, 410, 250]);

    add_block('simulink/Math Operations/Gain', [modelName '/FeedbackGain'], ...
        'Gain', '0.35', ...
        'Position', [255, 215, 300, 245]);

    % Rotate feedback blocks right-to-left for readability
    set_param([modelName '/CrosstalkDelay'], 'Orientation', 'left');
    set_param([modelName '/CrosstalkFilter'], 'Orientation', 'left');
    set_param([modelName '/FeedbackGain'], 'Orientation', 'left');

    % Connect forward path
    add_line(modelName, 'InputSource/1', 'Unbuffer/1', 'autorouting', 'on');
    add_line(modelName, 'Unbuffer/1', 'MicSum/1', 'autorouting', 'on');
    add_line(modelName, 'MicSum/1', 'ForwardGain/1', 'autorouting', 'on');
    add_line(modelName, 'ForwardGain/1', 'SafetyLimiter/1', 'autorouting', 'on');
    add_line(modelName, 'SafetyLimiter/1', 'Buffer/1', 'autorouting', 'on');
    add_line(modelName, 'Buffer/1', 'AudioOut/1', 'autorouting', 'on');

    % Connect feedback loop (sample-based around MicSum -> SafetyLimiter)
    add_line(modelName, 'SafetyLimiter/1', 'CrosstalkDelay/1', 'autorouting', 'on');
    add_line(modelName, 'CrosstalkDelay/1', 'CrosstalkFilter/1', 'autorouting', 'on');
    add_line(modelName, 'CrosstalkFilter/1', 'FeedbackGain/1', 'autorouting', 'on');
    add_line(modelName, 'FeedbackGain/1', 'MicSum/2', 'autorouting', 'on');

    save_system(modelName, modelPath);
    fprintf('Saved Simulink model to: %s\n', modelPath);
end
