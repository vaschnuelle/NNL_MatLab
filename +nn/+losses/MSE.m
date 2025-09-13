classdef MSE < handle
%NN.LOSSES.MSE Mean Squared Error (forward returns loss and dY).
    methods
        function [L, dY] = forward(~, yhat, y)
            Nb = size(y,1);
            R = (yhat - y);
            L = sum(R.^2, 'all') / Nb;
            dY = (2/Nb) * R;
        end
    end
end
