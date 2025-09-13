function yhat = predict(model, X)
%NN.PREDICT Forward-only inference helper.
    yhat = model.forward(X);
end
