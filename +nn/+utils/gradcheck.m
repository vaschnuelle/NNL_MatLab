function ok = gradcheck(layer, X, dY, eps)
%GRADCHECK Numerical gradient check for a single layer.
%   ok = gradcheck(layer, X, dY, eps) compares analytical dW/db vs finite diff.
if nargin<4
    eps = 1e-5; 
end

[~, cache] = layer.forward(X);

layer.backward(cache, dY);

dW_ana = layer.dW; 
db_ana = layer.db;

% numerical dW
dW_num = zeros(size(layer.W));
for i = 1:numel(layer.W)
    W0 = layer.W(i);
    layer.W(i) = W0 + eps;  
    y1 = layer.forward(X);
    L1 = sum((y1 - 0).^2, 'all');     % arbitrary squared output norm
    layer.W(i) = W0 - eps; 
    y2 = layer.forward(X);
    L2 = sum((y2 - 0).^2, 'all');
    dW_num(i) = (L1 - L2) / (2*eps);
    layer.W(i) = W0;
end

% numerical db
db_num = zeros(size(layer.b));
for i = 1:numel(layer.b)
    b0 = layer.b(i);
    layer.b(i) = b0 + eps; 
    y1 = layer.forward(X);
    L1 = sum((y1 - 0).^2, 'all');
    layer.b(i) = b0 - eps;  
    y2 = layer.forward(X);
    L2 = sum((y2 - 0).^2, 'all');
    db_num(i) = (L1 - L2) / (2*eps);
    layer.b(i) = b0;
end

num = norm(dW_ana(:)-dW_num(:)) + norm(db_ana(:)-db_num(:));
den = norm(dW_ana(:))+norm(dW_num(:))+norm(db_ana(:))+norm(db_num(:))+1e-12;
relerr = num/den;
ok = relerr < 1e-5;
fprintf('[gradcheck] relerr=%.3e | %s\n', relerr, string(ok));
end
