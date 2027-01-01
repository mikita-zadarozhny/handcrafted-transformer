package io.github.mikitazadarozhny.netz4j.math.function.activation.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;

public class ReLu implements ActivationFunction {

    public double compute(double value) {
        return Math.max(0, value);
    }

    public double derivative(double value) {
        return value <= 0 ? 0 : 1;
    }
}
