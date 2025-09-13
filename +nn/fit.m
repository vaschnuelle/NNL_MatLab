function history = fit(model, Xtr, ytr, Xva, yva, varargin)
%NN.FIT Train a model with MSE + SGD.
%   history = nn.fit(model, Xtr, ytr, Xva, yva, 'Epochs',E,'BatchSize',B,'LR',lr,'Momentum',m)

p = inputParser;
addParameter(p,'Epochs',400);
addParameter(p,'BatchSize',32);
addParameter(p,'LR',0.05);
addParameter(p,'Momentum',0.0);
parse(p, varargin{:});
epochs  = p.Results.Epochs;
batch_size = p.Results.BatchSize;
learning_rate = p.Results.LR; MOM = p.Results.Momentum;

criterion = nn.losses.MSE();
optim = nn.optim.SGD(learning_rate, MOM);

N = size(Xtr,1);
history.train_loss = zeros(epochs,1);
history.val_loss   = zeros(epochs,1);

for epoch = 1:epochs
    idx = randperm(N);
    for s = 1:batch_size:N
        id = idx(s:min(s+batch_size-1,N));
        xb = Xtr(id,:); yb = ytr(id,:);
        [yhat, caches] = model.forward(xb);
        [~, dY] = criterion.forward(yhat, yb);
        model.zeroGrad();
        model.backward(caches, dY);
        P = model.params();
        P = optim.step(P);
        model.assign_(P);
    end
    % book-keeping
    ytr_hat = model.forward(Xtr);
    yva_hat = model.forward(Xva);
    history.train_loss(epoch) = criterion.forward(ytr_hat, ytr);
    history.val_loss(epoch)   = criterion.forward(yva_hat, yva);
end
end
