classdef SGD < handle
    properties
        lr (1,1) double = 0.05
        momentum (1,1) double = 0.0
        v cell = {}
    end
    methods
        function obj = SGD(lr, momentum)
            if nargin>=1, obj.lr = lr; end
            if nargin>=2, obj.momentum = momentum; end
        end

        function params = step(obj, params)   % <-- return updated params
            if isempty(obj.v), obj.v = cell(size(params)); end
            for i = 1:numel(params)
                p = params{i};
                if isempty(obj.v{i})
                    obj.v{i} = struct('W', zeros(size(p.W)), 'b', zeros(size(p.b)));
                end
                obj.v{i}.W = obj.momentum*obj.v{i}.W - obj.lr*p.dW;
                obj.v{i}.b = obj.momentum*obj.v{i}.b - obj.lr*p.db;

                p.W = p.W + obj.v{i}.W;
                p.b = p.b + obj.v{i}.b;
                params{i} = p;  % write back into the cell we'll return
            end
        end
    end
end
