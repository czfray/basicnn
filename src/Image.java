public class Image {

    private int rowNum;
    private int colNum;
    private double[] data;
    private int label;

    public Image(int rowNum, int colNum){
        this.rowNum = rowNum;
        this.colNum = colNum;
        this.data = new double[rowNum * colNum];
    }

    public void setPixel(int row, int col, double value){
        data[row * colNum + col] = value;
    }

    public void setLabel(int label){
        this.label = label;
    }

    public void print(){
        System.out.println();
        for (int i = 0; i < rowNum * colNum; i++){
            if (i % colNum == 0) System.out.println();
            System.out.print(data[i] > 0.45? "■ " : "□ ");
        }
        System.out.println("Label: " + label);
    }

    public double[] getData(){
        return data;
    }

    public int getLabel(){
        return label;
    }
}
