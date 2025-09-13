classdef ReLU < handle
%NN.ACTIVATIONS.RELU Elementwise ReLU: A = max(Z,0)

    properties
        mask   % logical mask (Z>0)
    end

    methods
        function [A, cache] = forward(obj, Z)
            obj.mask = Z > 0;
            A = max(Z, 0);
            cache = [];
        end

        function backward(obj, ~, dA) %#ok<INUSD>
            % no parameter grads to accumulate
        end

        function dZ = gradInput(obj, ~, dA)
            dZ = dA .* obj.mask;
        end

        function zeroGrad(~), end
        function P = params(~), P = []; end
        function assign_(~, ~), end
    end
end
