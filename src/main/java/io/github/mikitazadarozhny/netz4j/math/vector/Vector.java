package io.github.mikitazadarozhny.netz4j.math.vector;

import java.util.Arrays;
import java.util.Objects;

public class Vector {

    public static class BulkUpdate {

        private double[] tmpValues;

        private BulkUpdate(Vector vector) {
            tmpValues = vector.values.clone();
        }

        public Vector.BulkUpdate set(int index, double value) {
            if (tmpValues == null) {
                throw new IllegalStateException("Bulk update has already been applied.");
            }
            tmpValues[index] = value;
            return this;
        }

        public Vector apply() {
            if (tmpValues == null) {
                throw new IllegalStateException("Bulk update has already been applied.");
            }
            Vector result = new Vector(tmpValues);
            tmpValues = null;
            return result;
        }
    }

    private final int dimensions;
    private final double[] values;

    private Vector(double[] values) {
        this.dimensions = values.length;
        this.values = values;
    }

    public static Vector of(double[] values) {
        return new Vector(values.clone());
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

    public Vector.BulkUpdate bulkUpdate() {
        return new Vector.BulkUpdate(this);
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
