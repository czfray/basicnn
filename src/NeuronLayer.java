public class NeuronLayer {
    private int inputNum;
    private int outputNum;
    private double[][] weights;
    private double[] biases;

    public NeuronLayer(int inputNum, int outputNum, boolean randomise){
        this.inputNum = inputNum;
        this.outputNum = outputNum;
        this.weights = new double[outputNum][inputNum];
        this.biases = new double[outputNum];
        for (int i = 0; i < outputNum; i++) {
            this.biases[i] = 0;
            double xavierLimit = Math.sqrt(6.0 / (inputNum + outputNum));
            for (int j = 0; j < inputNum; j++) {
                this.weights[i][j] = randomise? (Math.random() * 2 - 1) * xavierLimit: 0;
            }
        }
    }

    public NeuronLayer(double[][] weights, double[] biases){
        if (weights.length != biases.length)
            throw new RuntimeException("Input number in weights is different from biases number");

        this.weights = weights;
        this.biases = biases;
        this.outputNum = weights.length;
        this.inputNum = weights[0].length;
    }

    public double[] calculateOutput(double[] input){
        if (input.length != inputNum) throw new RuntimeException("Input array size is incorrect.");

        double[] output = new double[outputNum];
        for (int i = 0; i < outputNum; i++) {
            double value = biases[i];
            for (int j = 0; j < inputNum; j++) {
                value += input[j] * weights[i][j];
            }
            output[i] = sigmoid(value);
        }
        return output;
    }

    public double sigmoid(double x){
        return 1.0 / (1.0 + Math.exp(-x));
    }

    public void add(NeuronLayer other, double weight){
        for (int i = 0; i < weights.length; i++) {
            //For each neuron
            biases[i] += weight * other.biases[i];
            for (int j = 0; j < weights[i].length; j++) {
                weights[i][j] += weight * other.weights[i][j];
            }
        }
    }

    public void minus(NeuronLayer other, double weight){
        for (int i = 0; i < weights.length; i++) {
            //For each neuron
            biases[i] -= weight * other.biases[i];
            for (int j = 0; j < weights[i].length; j++) {
                weights[i][j] -= weight * other.weights[i][j];
            }
        }
    }

    public double[] getBiases() {
        return biases;
    }

    public double[][] getWeights(){
        return weights;
    }
}
