import java.io.IOException;
import java.util.Arrays;

public class Main{
    public static void main(String[] args) throws IOException {
        ImageSet trainImages = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
        Image test = trainImages.getImage(30000);
        test.print();
        NeuronNetwork network = new NeuronNetwork(new int[] {28 * 28, 16, 16, 10});
        System.out.println(Arrays.toString(network.calculateOutput(test.getData())));
    }
}