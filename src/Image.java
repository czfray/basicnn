public class Image {

    private int rowNum;
    private int colNum;
    private double[][] data;
    private int label;

    public Image(int rowNum, int colNum){
        this.rowNum = rowNum;
        this.colNum = colNum;
        this.data = new double[rowNum][colNum];
    }

    public void setPixel(int row, int col, double value){
        data[row][col] = value;
    }

    public void setLabel(int label){
        this.label = label;
    }

    public void print(){
        System.out.println();
        for (int row = 0; row < rowNum; row++){
            for (int col = 0; col < colNum; col++){
                System.out.print(data[row][col] > 0.45? "■ " : "□ ");
            }
            System.out.println();
        }
        System.out.println("Label: " + label);
    }

    public int getLabel(){
        return label;
    }
}
