package org.mikita.math.vector;

import java.util.Arrays;
import java.util.Objects;

public class Vector {

    private final int dimensions;
    private final double[] values;

    private Vector(double[] values) {
        this.dimensions = values.length;
        this.values = values.clone();
    }

    public static Vector of(double[] values) {
        return new Vector(values);
    }

    public static Vector zeros(int dimensions) {
        return new Vector(new double[dimensions]);
    }

    public int getDimensions() {
        return dimensions;
    }

    public double get(int index) {
        return values[index];
    }

    public Vector set(int index, double value) {
        Vector result = Vector.of(values);
        result.values[index] = value;
        return result;
    }

    public Vector scaled(double scalar) {
        Vector result = Vector.zeros(values.length);

        for (int i = 0; i < dimensions; i++) {
            result.values[i] = values[i] * scalar;
        }

        return result;
    }

    public double dotProduct(Vector vector) {
        if(dimensions != vector.dimensions) {
            throw new IllegalArgumentException("Cannot dot product for two vectors with different dimensionality.");
        }

        double result = 0d;

        for (int i = 0; i < dimensions; i++) {
            result += values[i] * vector.values[i];
        }

        return result;
    }

    public Vector add(Vector vector) {
        if(dimensions != vector.dimensions) {
            throw new IllegalArgumentException("Cannot sum two vectors with different dimensionality.");
        }

        Vector result = Vector.zeros(dimensions);

        for (int i = 0; i < dimensions; i++) {
            result.values[i] = values[i] + vector.values[i];
        }

        return result;
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof Vector vector)) return false;
        return dimensions == vector.dimensions && Objects.deepEquals(values, vector.values);
    }

    @Override
    public int hashCode() {
        return Objects.hash(dimensions, Arrays.hashCode(values));
    }
}
