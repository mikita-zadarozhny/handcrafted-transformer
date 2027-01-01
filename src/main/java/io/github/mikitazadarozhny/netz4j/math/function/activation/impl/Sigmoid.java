package io.github.mikitazadarozhny.netz4j.math.function.activation.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;

public class Sigmoid implements ActivationFunction {

    public double compute(double value) {
        return 1.0 / (1.0 + Math.exp(-value));
    }

    public double derivative(double value) {
        return compute(value) * (1.0 - compute(value));
    }
}
