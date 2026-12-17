import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;

public class Trainer {

    public static int INPUT_LAYER_SIZE = 28 * 28;
    public static int[] NETWORK_STRUCT = new int[] {INPUT_LAYER_SIZE, 64, 32, 10};
    public static int BATCH_SIZE = 128;
    public static double LEARNING_RATE = 0.1;

    private ImageSet images;
    private NeuronNetwork network;

    private ImageSet testImages;

    public Trainer() throws IOException {
        images = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
        network = new NeuronNetwork(NETWORK_STRUCT, true);
        testImages = new ImageSet("./mnist/t10k-images-idx3-ubyte", "./mnist/t10k-labels-idx1-ubyte");
    }

    public void train(){
        for (int i = 0; i < images.getSize(); i += BATCH_SIZE) {
            //For a batch of image
            int batchSize = Math.min(images.getSize() - i, BATCH_SIZE);
            double batchCost = 0;
            NeuronNetwork batchDeltasNetwork = new NeuronNetwork(NETWORK_STRUCT, false);

            for (int j = 0; j < batchSize; j++) {
                //For an image
                Image image = images.getImage(i + j);
                ArrayList<double[]> outputs = network.calculateOutput(image.getData());
                batchCost += calculateCost(outputs.getLast(), image.getLabel()) / batchSize;

                NeuronLayer[] imageDeltas = new NeuronLayer[outputs.size()];
                for (int k = outputs.size() - 1; k >= 0; k--) {
                    //For every layer
                    double[] layerOutput = outputs.get(k);
                    double[] lastLayerOutput = k >= 1? outputs.get(k - 1): image.getData();
                    double[] deltas = new double[layerOutput.length];
                    double[][] deltaWeights = new double[layerOutput.length][lastLayerOutput.length];

                    for (int l = 0; l < layerOutput.length; l++) {
                        //For each neuron
                        double outputValue = layerOutput[l];

                        double deltaSigmoid = outputValue * (1 - outputValue);
                        double deltaCost = 0;
                        if (k == outputs.size() - 1){
                            double expectedValue = (l == image.getLabel()? 1.0: 0.0);
                            deltaCost = 2 * (outputValue - expectedValue);
                        } else {
                            double[] nextLayerDeltas = imageDeltas[k + 1].getBiases();
                            double[][] nextLayerWeights = network.getLayer(k + 1).getWeights();
                            for (int m = 0; m < nextLayerWeights.length; m++) {
                                deltaCost += nextLayerDeltas[m] * nextLayerWeights[m][l];
                            }
                        }

                        double delta = deltaSigmoid * deltaCost;
                        double[] deltaWeight = new double[lastLayerOutput.length];
                        for (int m = 0; m < lastLayerOutput.length; m++) {
                            //For each weight
                            deltaWeight[m] = delta * lastLayerOutput[m];

                        }
                        deltas[l] = deltaSigmoid * deltaCost;
                        deltaWeights[l] = deltaWeight;
                    }

                    NeuronLayer deltaLayer = new NeuronLayer(deltaWeights, deltas);
                    imageDeltas[k] = deltaLayer;
                }
                batchDeltasNetwork.add(new NeuronNetwork(imageDeltas), 1.0 / batchSize);
                //System.out.println("-> Processed " + (i + j) + " image.");
            }
            network.minus(batchDeltasNetwork, LEARNING_RATE);
            System.out.println("-> BATCH FINISHED (" + i + "): Cost " + batchCost);
        }
    }

    public void trainNTimes(int n){
        for (int i = 0; i < n; i++) {
            System.out.println("Starting the process the " + i + "th time.");
            train();
        }

        //TODO remove from here
        for (int i = 0; i < 10; i++) {
            Image testImage = testImages.getImage(i);
            testImage.print();
            System.out.println(Arrays.toString(network.calculateOutput(testImage.getData()).getLast()));
        }
    }

    private double calculateCost(double[] output, double label){
        double cost = 0;
        for (int i = 0; i < output.length; i++) {
            double expected = (i == label? 1.0: 0.0);
            cost += (output[i] - expected) * (output[i] - expected);
        }
        return cost;
    }
}
