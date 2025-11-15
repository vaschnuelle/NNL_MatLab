classdef BCE < handle
%NN.LOSSES.BCE Binary Cross Entropy (forward returns loss and dY)
% INPUTS: yhat = predictions from network, y = true binary labels
% OUTPUTS: L = loss value, dY = derivative of activation function
    methods
        
            function [L, dY] = forward(~, yhat, y)
                % Gets number of samples
                Nb = size(y,1);

                % Prevents log(0)
                epsilon = 1e-7;
                min = epsilon;
                max = 1 - epsilon;

                % Predictions must be within min/max range
                yhat = min(yhat, min);
                yhat  = max(yhat, max);

                % BCE loss: -mean(y*log(yhat) + (1-y)*log(1-yhat))
                L = -sum(y .* log(yhat) + (1 - yhat) .* log(1 - yhat));
                dY  = (yhat - y) / Nb;
                    
            end
    end
end