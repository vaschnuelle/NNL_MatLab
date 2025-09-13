function startup
%STARTUP add package to MATLAB path (call once per session)
here = fileparts(mfilename('fullpath'));
addpath(genpath(here));
fprintf('[nn] Added %s to path.\n', here);
end