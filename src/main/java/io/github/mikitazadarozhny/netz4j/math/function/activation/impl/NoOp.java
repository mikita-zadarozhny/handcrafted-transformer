package io.github.mikitazadarozhny.netz4j.math.function.activation.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;

public class NoOp implements ActivationFunction {

    public double compute(double value) {
        return value;
    }

    public double derivative(double value) {
        return 1;
    }
}
