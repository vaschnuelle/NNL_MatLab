classdef BCE < handle
%NN.LOSSES.BCE Binary Cross Entropy ()   
    methods
        %Loss, dY 
            function [L, dY] = forward(~, yhat, y)
                Nb = size(y,1);

                epsilon = 1e-7;
                min = epsilon;
                max = 1 - epsilon;

                yhat = min(yhat, min);
                yhat  = max(yhat, max);


                L = -sum(y .* log(yhat) + (1 - yhat) .* log(1 - yhat));
                dY  = (yhat - y) / Nb;
                     
            end
    end
end