classdef sigmoid < handle
   %NN.ACTIVATIONS.SIGMOID σ(x) = 1 / (1 + e^(-x))
   % used for binary classification

    properties
       actOut % stores outputs after activation sigmoid has been applied
    end

    methods
        function [A, cache] = forward(obj, z)
            A = 1 ./ (1 + exp(-z));
            obj.actOut = A;
            cache = [];
        end

        
        function backward(obj, ~, dA) %#ok<INUSD>
            % no parameter grads to accumulate
        end

         function dZ = gradInput(obj, ~, dA)
            dZ = dA .*(obj.actOut .* (1 - obj.actOut)); %DERIVATIVE OF SIGMOID: σ(x)' = σ(x) * (1 - σ(x))
         end

        function zeroGrad(~), end
        function P = params(~), P = []; end
        function assign_(~, ~), end


  
    end
end