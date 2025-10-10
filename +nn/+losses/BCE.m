classdef BCE < handle
%NN.LOSSES.BCE Binary Cross Entropy ()   
    methods
        %Loss, dY 
            function [L, dY] = forward(~, yhat, y)
                Nb = size(y,1);

                epsilon = 1e-7;
                min_val = epsilon;
                max_val = 1 - epsilon;

                yhat = min(yhat, min_val);
                yhat  = max(yhat, max_val);


                L = -sum(y .* log(yhat) + (1 - yhat) .* log(1 - yhat));
                dY  = (yhat - y) / Nb;
                     
            end
    end
end