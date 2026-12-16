import java.io.IOException;
import java.util.Arrays;

public class Main{
    public static void main(String[] args) throws IOException {

        Trainer trainer = new Trainer();

        ImageSet trainImages = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
        Image test = trainImages.getImage(30000);
        test.print();
        NeuronNetwork network = new NeuronNetwork(new int[] {28 * 28, 16, 16, 10});
        double[] output = network.calculateOutput(test.getData());
        System.out.println(Arrays.toString(output));
        System.out.println(NeuronNetwork.calculateCost(output, test.getLabel()));
    }
}