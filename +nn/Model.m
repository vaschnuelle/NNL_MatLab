classdef Model < handle
%NN.MODEL Minimal sequential container.
%   Layers are applied in order during forward(), then in reverse during backward().
%   Requirements for each layer:
%     [Y, cache] = layer.forward(X)
%      layer.backward(cache, dY)   % must set layer.dW/db if parametric
%      dX = layer.gradInput(cache)
%      layer.zeroGrad()
%      S = layer.params()          % [] or struct('W',...,'b',...,'dW',...,'db',...)
%      layer.assign_(S)            % write back updated params

    properties
        layers cell = {}
    end

    methods
        function obj = Model(layers)
            if nargin>0
                obj.layers = layers; 
            end
        end

        function [Y, caches] = forward(obj, X)
            caches = cell(numel(obj.layers),1);
            A = X;
            for i = 1:numel(obj.layers)
                [A, caches{i}] = obj.layers{i}.forward(A);
            end
            Y = A;
        end

        function backward(obj, caches, dY)
            g = dY;
            for i = numel(obj.layers):-1:1
                obj.layers{i}.backward(caches{i}, g);
                g = obj.layers{i}.gradInput(caches{i},g);
            end
        end

        function zeroGrad(obj)
            for i = 1:numel(obj.layers)
                obj.layers{i}.zeroGrad();
            end
        end

        function P = params(obj)
            P = {};
            for i = 1:numel(obj.layers)
                pi = obj.layers{i}.params();
                if ~isempty(pi), P{end+1} = pi; %#ok<AGROW>
                end
            end
        end

        function assign_(obj, P)
            k = 1;
            for i = 1:numel(obj.layers)
                pi = obj.layers{i}.params();
                if ~isempty(pi)
                    obj.layers{i}.assign_(P{k});
                    k = k + 1;
                end
            end
        end
    end
end
