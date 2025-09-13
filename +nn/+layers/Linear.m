classdef Linear < handle
    properties
        W
        b
        dW
        db
        lastX 
        fan_in (1,1) double
        fan_out (1,1) double
    end
    methods
        function obj = Linear(fan_in, fan_out, init)
            if nargin<3 
                init="he"; 
            end
            obj.fan_in=fan_in; 
            obj.fan_out=fan_out;
            s = strcmpi(init,"glorot") * sqrt(2/(fan_in+fan_out)) + ...
                ~strcmpi(init,"glorot") * sqrt(2/fan_in);
            obj.W = s*randn(fan_in,fan_out); 
            obj.b = zeros(1,fan_out);
            obj.dW = zeros(fan_in,fan_out); 
            obj.db = zeros(1,fan_out);
        end
        
        function [Y, cache] = forward(obj,X)
            Y = X*obj.W + obj.b; 
            obj.lastX=X; 
            cache=[]; 
        end

        function backward(obj, ~, dY)
            obj.dW = obj.lastX.'*dY; 
            obj.db = sum(dY,1); 
        end

        function dX = gradInput(obj, ~, dY)
            dX = dY * obj.W.'; 
        end

        function zeroGrad(obj)
            obj.dW(:)=0; 
            obj.db(:)=0; 
        end

        function P = params(obj)
            P = struct('W',{obj.W},'b',{obj.b},'dW',{obj.dW},'db',{obj.db}); 
        end

        function assign_(obj,P)
            obj.W=P.W; 
            obj.b=P.b; 
        end
    end
end
