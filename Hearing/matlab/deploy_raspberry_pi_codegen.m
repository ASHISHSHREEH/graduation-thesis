%% Embedded Deployment: MATLAB Coder C Generation & Raspberry Pi Simulink Target
% Automates embedded deployment artifacts from MATLAB/Simulink:
%   1. Generates a static-memory C library (`hearing_aid_step2_c`) via MATLAB Coder
%      (`codegen`) for a fixed 32-sample frame entry point (`ha_codegen_entry.m`).
%   2. Optionally configures `hearing_aid_step2.slx` for the Simulink Support Package
%      for Raspberry Pi Hardware (`HardwareBoard = 'Raspberry Pi'`).
%
% Requirements: MATLAB Coder, DSP System Toolbox, Audio Toolbox;
%               (optional) Simulink Support Package for Raspberry Pi Hardware.

function deploy_raspberry_pi_codegen(buildTarget)
    if nargin < 1 || isempty(buildTarget), buildTarget = 'codegen'; end

    scriptDir = fileparts(mfilename('fullpath'));
    rootDir   = fileparts(scriptDir);
    outCodeDir = fullfile(rootDir, 'outputs', 'matlab_codegen');
    if ~exist(outCodeDir, 'dir'), mkdir(outCodeDir); end

    % Create fixed-frame MATLAB Coder entry point if not present
    entryFile = fullfile(scriptDir, 'ha_codegen_entry.m');
    fid = fopen(entryFile, 'w');
    fprintf(fid, '%s\n', ...
        'function y = ha_codegen_entry(x) %#codegen', ...
        '% Fixed-frame (32x1 double @ 16 kHz) entry point for MATLAB Coder C/C++ generation.', ...
        'persistent xover c1 c2 c3 c4 eq agco', ...
        'fs = 16000;', ...
        'if isempty(xover)', ...
        '    xover = crossoverFilter(''NumCrossovers'', 3, ''CrossoverFrequencies'', [500 1500 3500], ''CrossoverSlopes'', [24 24 24], ''SampleRate'', fs);', ...
        '    c1 = compressor(''Threshold'', -35, ''Ratio'', 1.5, ''AttackTime'', 0.008, ''ReleaseTime'', 0.100, ''MakeUpGainMode'', ''Property'', ''MakeUpGain'', 4.0, ''SampleRate'', fs);', ...
        '    c2 = compressor(''Threshold'', -38, ''Ratio'', 1.8, ''AttackTime'', 0.006, ''ReleaseTime'', 0.080, ''MakeUpGainMode'', ''Property'', ''MakeUpGain'', 7.0, ''SampleRate'', fs);', ...
        '    c3 = compressor(''Threshold'', -42, ''Ratio'', 2.2, ''AttackTime'', 0.004, ''ReleaseTime'', 0.060, ''MakeUpGainMode'', ''Property'', ''MakeUpGain'', 10.0, ''SampleRate'', fs);', ...
        '    c4 = compressor(''Threshold'', -45, ''Ratio'', 2.5, ''AttackTime'', 0.003, ''ReleaseTime'', 0.050, ''MakeUpGainMode'', ''Property'', ''MakeUpGain'', 12.0, ''SampleRate'', fs);', ...
        '    eq = multibandParametricEQ(''NumEQBands'', 4, ''Frequencies'', [500 1000 2000 4000], ''QualityFactors'', [0.9 1 1 1], ''PeakGains'', [0 2 5 7], ''SampleRate'', fs);', ...
        '    agco = limiter(''Threshold'', -3.0, ''AttackTime'', 0.001, ''ReleaseTime'', 0.040, ''SampleRate'', fs);', ...
        'end', ...
        '[b1, b2, b3, b4] = xover(x);', ...
        'y = tanh(agco(eq(c1(b1) + c2(b2) + c3(b3) + c4(b4))));', ...
        'end');
    fclose(fid);

    if strcmpi(buildTarget, 'codegen') || strcmpi(buildTarget, 'all')
        if exist('codegen', 'file')
            cfg = coder.config('lib');
            cfg.EnableDynamicMemoryAllocation = false;
            cfg.GenerateReport = true;
            cfg.TargetLang = 'C';
            xType = coder.typeof(zeros(32, 1));
            codegen('-config', cfg, '-d', outCodeDir, entryFile, '-args', {xType});
            fprintf('Generated static-memory C library in: %s\n', outCodeDir);
        else
            fprintf('MATLAB Coder (codegen) not found; created entry point at: %s\n', entryFile);
        end
    end

    if strcmpi(buildTarget, 'raspi') || strcmpi(buildTarget, 'all')
        modelPath = build_hearing_aid_simulink_model(true);
        [~, modelName] = fileparts(modelPath);
        try
            set_param(modelName, 'HardwareBoard', 'Raspberry Pi');
            save_system(modelName);
            fprintf('Configured %s for Raspberry Pi hardware target. Run slbuild(''%s'') to deploy.\n', ...
                modelName, modelName);
        catch ME
            warning('Raspberry Pi Support Package not installed or unavailable: %s', ME.message);
        end
    end
end
