'''
Xinyue Yang
CS5001 2025 fall
Final Project Titanic Survival Prediction System
'''
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

print("Imported done!")

'''
1) Contains 2 Classes that you create
2) Organizes information into an appropriate data structure (list, dictionary, set, etc)
3) Has a basic interface so the user knows how to interact with things
4) Is thoroughly tested
5) Manipulates the information in some way (ie searching/sorting/printing to a file)
'''

# step 1 data explore
class Explore:
    def __init__(self, df):
        self.df = df

    def basic_info(self):
        '''
        the purpose of this method is to have a overview of data size, 
        shape is the size of dataset, it will shown in(rows, columns), I want to show how many passengers and how many features.
        missing values, it will show how many missing values per column
        and distribution of numerical features, it will show some basic descriptive statistics, like mean, standard deviation, mininum, maxinum, quartiles for columns.
        '''
        print("Shape:", self.df.shape)
        print("Missing values:", self.df.isna().sum())
        print("Describe:", self.df.describe())


#step 2 preprocess
class Preprocess:
    def __init__(self, df):
        self.df = df
    def show_head(self, n):
        '''
        the purpose of this method is to show first n rows of the dataset fully without any omitting any content.
        '''
        print(self.df.head(n).to_string())

    def clean(self):
        '''
        the purpose of this method is to clean features for ML model training.
        the operations performed are as follows:
        Use median to fill missing values for Age, Fare, Embarked
        Extract Cabin letter
        Create FamilySize and IsAlone features
        Extract Title from Name
        Drop noisy columns (Name, Ticket)
        '''
        df = self.df
        # Use median to fill missing values for Age, Fare, Embarked
        df['Age'] = df['Age'].fillna(df['Age'].median())
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        df['Embarked'] = df['Embarked'].fillna('S')
        # Extract Cabin letter
        df['Cabin_letter'] = df['Cabin'].notna().map({True: 'L', False: 'U'})
        # Create new features
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        '''
        (UPDATE)
        Originally, I extract Title from Name and like this,:
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False).fillna('U')
        However, Title was removed because it adds complexity to user input in interactive prediction and does not significantly improve model accuracy
        so there is an update that Title feature is not included in the model anymore.

        Cabin feature was simplified to a binary indicator representing whether cabin information is known(L) or unknown(U), instead of extracting the alphabetical prefix.
        '''
        # Drop noisy columns
        df.drop(['Name', 'Ticket','PassengerId'], axis=1, inplace=True, errors='ignore')
        print("Data preprocess completed!")
    
    def survival_featurea_correlation(self):
        '''
        the purpose of this method is to visualize the correlation between survival and features
        it will computes Pearson correlation and use a correlation heatmap to detect strong/weak correlation.
        '''
        corr = self.df.corr(numeric_only=True)
        corr_with_survival = corr['Survived'].drop('Survived').to_frame(name='Correlation')
        '''
        the purpose of dropping('Survived') is to remove the Survived with itself correlation value (always 1.0)
        '''
        print(f"Correlation with Survived:\n{corr_with_survival}")
        sns.heatmap(corr_with_survival, annot=True)
        plt.title("Correlation Heatmap")
        plt.show()

#step 3 train model
class Train:
    '''
    the purpose of this class is to train and evaluate machine learning models.
    This class use a Random Forest and a Logistic Regression model and evaluate their performance accuracy,
    and interactively predict survival for a single passenger based on user input.
    '''
    
    def __init__(self):
        self.rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
        '''
        Random Forest model parameters(n_estimators=100, max_depth=5) were chosen as the optimal values based on tuning on the Kaggle test set
        '''
        self.lr_model = LogisticRegression(max_iter=1000)
        self.features = ["Pclass", "Sex", "Age","Embarked", "SibSp","Fare", "Parch", "Cabin_letter", "FamilySize", "IsAlone"]
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None

    def prepare_data(self, train_df, test_size=0.2):
        '''
        the purpose of this method is extracts the target variable, applies one-hot encoding to categorical features
        '''
        y = train_df["Survived"]
        X = pd.get_dummies(train_df[self.features])

        from sklearn.model_selection import train_test_split
        '''
        the purpose of this is to split the data into training and validation sets. 
        Fraction of the data to use for the validation set to 0.2 (20%).
        '''
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42)
        self.X_train, self.X_val = X_train, X_val
        self.y_train, self.y_val = y_train, y_val
        print("Data prepared for training!")

    def train_random_forest(self):
        self.rf_model.fit(self.X_train, self.y_train)
        print("Random Forest model trained!")

    def evaluate_random_forest(self):
        preds = self.rf_model.predict(self.X_val)
        acc = accuracy_score(self.y_val, preds)
        print(f"Random Forest Accuracy: {acc:.4f}")

    def train_logistic_regression(self):
        if len(set(self.y_train)) < 2:
            print("Logistic Regression skipped (only one class in training set).")
            self.lr_model = None
            return
        self.lr_model.fit(self.X_train, self.y_train)
        print("Logistic Regression model trained!")

    def evaluate_logistic_regression(self):
        preds = self.lr_model.predict(self.X_val)
        acc = accuracy_score(self.y_val, preds)
        print(f"Logistic Regression Accuracy: {acc:.4f}")
    
    def interactive_prediction(self):
        '''
        the purpose of this method is to predict survival for a single passenger based on user input.
        The user select a model (Random Forest or Logistic Regression), enter feature values for a hypothetical passenger. The method prints whether
        the passenger survived according to the chosen model.
        (UPDATE)
        Ask user to choose model (rf or lr) add ('rf' for RandomForest, 'lr' for LogisticRegression)
        If the number of invalid attempts exceeds 5, the function terminates and returns to main manu

        Because the majority of passengers in the dataset do not have cabin information, the Cabin feature is set to ‘U’ (unknown) by default in the interactive prediction step.
        Users only need to explicitly enter ‘L’ if they want to test how having known cabin information influences the prediction outcome.

        '''
        attempts = 0
        while attempts < 5:
            choice = input("Select model: rf or lr ('rf' for RandomForest, 'lr' for LogisticRegression): ").strip().lower()#
            if choice in ['rf','lr']:
                break
            attempts += 1
            print(f"Invalid choice, please try again. ({attempts}/5)")
        if  attempts == 5:
            print("Too many invalid attempts. Returning to main menu.")
            return 
        
        print("Enter passenger you want to predict")
        
        feature_info = {"Pclass": "Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd)",
        "Sex": "Sex of the passenger (male/female)",
        "Age": "Age of the passenger in years",
        "SibSp": "Number of siblings/spouses aboard",
        "Parch": "Number of parents/children aboard",
        "Fare": "Ticket fare",
        "Embarked": "Port of Embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)",
        "Cabin_letter": "First letter of cabin (A-U, or U if unknown)",}
        
        print("Let me introduce at first:")
        for feature, description in feature_info.items():
            print(f"{feature}: {description}")
        '''
        I use dictionary and for loop to store and print feature descriptions
        '''
        Pclass = int(input("Enter passenger class (1, 2, 3): "))
        Sex = input("Enter sex (m/f, m for male, f for female): ").strip().lower()
        Age = float(input("Enter age: "))
        SibSp = int(input("Enter number of siblings/spouses aboard: "))
        Parch = int(input("Enter number of parents/children aboard: "))
        Fare = float(input("Enter fare: "))
        Embarked = input("Enter embark port (C, Q, S): ").strip().upper()
        Cabin_letter = input("Cabin known?(L/U) Enter 'L' for known, 'U' for unknown: ").strip().upper()
        Cabin_letter = 'L' if Cabin_letter == 'L' else 'U'
    
        FamilySize = SibSp + Parch + 1
        IsAlone = int(FamilySize == 1)

        passenger = pd.DataFrame([{
            "Pclass": Pclass,
            "Sex": Sex,
            "Age": Age,
            "SibSp": SibSp,
            "Parch": Parch,
            "Fare": Fare,
            "Embarked": Embarked,
            "Cabin_letter": Cabin_letter,
            "FamilySize": FamilySize,
            "IsAlone": IsAlone}])
    
        passenger_encoded = pd.get_dummies(passenger)
        passenger_encoded = passenger_encoded.reindex(columns=self.X_train.columns, fill_value=0)
        '''
        the purpose is to convert the single passenger input into one-hot encodced features and ensure the input has the same structure as the data used for training
        '''

        if choice == "lr":
            pred = self.lr_model.predict(passenger_encoded)[0]
            print("Logistic Regression Prediction:")
        else:
            pred = self.rf_model.predict(passenger_encoded)[0]
            print("Random Forest Prediction:")

        print("Survived!" if pred == 1 else "Did not survive.")
    
#step 4 welcome to Eileen's Titanic Survival Prediction System
def main():
    try:
        train_df = pd.read_csv("train.csv")
        print("Welcome to Eileen's Titanic Survival Prediction System")
        '''
        the purpose of this function is to load the training dataset("train.csv"), 
        if the dataset is successfully loaded, a welcome messagewill be printed and the menu can execute.
        '''
    except FileNotFoundError:
        print("Error: 'train.csv' not found!")
        '''
        file 'train.csv' cannot be located in the working directory.
        '''
        return
    except pd.errors.EmptyDataError:
        print("Error: 'train.csv' is empty.")
        '''
        file exists but contains no data. 
        '''
        return
    except pd.errors.ParserError:
        print("Error: Failed to parse 'train.csv'.")
        '''
        file exists but has invalid formatting, preventing proper parsing.
        '''
        return
    except:
        print("Unexpected error while loading train.csv")
        '''
        any unexpected error during loading
        '''
        return
    
    explorer = Explore(train_df.copy())
    preprocessor = Preprocess(train_df.copy())
    '''
    Return a deep copy of the dataFrame so that modifications do not affect the original training data
    '''
    trainer = Train()

    preprocessed = False
    model_trained = False

    while True:
        print("\n===== Titanic Survival Prediction System =====")
        print("1. Explore dataset (size, missing, describe)")
        print("2. Show first N rows")
        print("3. Preprocess data")
        print("4. Prepare data & train models")
        print("5. Evaluate models")
        print("6. Interactive prediction")
        print("7. Exit")

        choice = input("Enter your choice: ").strip()

        # 1. Date exploration
        if choice == "1":
            explorer.basic_info()


        #  2. Show head  
        elif choice == "2":
            '''
            As the dataset has 891 lines of data, so the user can choose how many lines of dataset to display.
            if the user input a invalid n, they can repeatedly input until enter a valid number
            If the user enters a non-numeric input, a ValueError is raised and the system prints an error message. The user may need to start over.
            '''
            try:
                n = int(input("How many rows to show? "))
                while n < 1 or n > 891:
                    print("Please enter a number between 1 and 891.")
                    n = int(input("How many rows to show? "))
                preprocessor.show_head(n)
            except ValueError:
                print("Invalid number! Please try again.")
             

        #  3. Preprocess 
        elif choice == "3":
            '''
            THis choice is for users to Preprocess the dataset for model training.
            this choice will perform the steps explained in clean()
            If the user chooses 'Y', correlation heatmap will display.
            the user must preprocess dataset before train model in choice 4.
            '''
            preprocessor.clean()
            train_df = preprocessor.df
            preprocessed = True
            '''
            the default preprocessed is False, only in this step preprocessed = True, can proceed to the next step.
            '''
            c = input("Do you want to have a overview of correlation between survival and feature?(Y/N)").strip().upper()
            if c == "Y":
                preprocessor.survival_featurea_correlation()

        #  4. Train Models 
        elif choice == "4":
            '''
            the purpose if this choice is to ensure two model is trained successfully
            '''
            if not preprocessed:
                print("Please preprocess the data first (choice 3)")
                continue
    
            trainer.prepare_data(train_df)
            trainer.train_random_forest()
            trainer.train_logistic_regression()
            model_trained = True

        # 5. Evaluate Models
        elif choice == "5":
            '''
            the purpose if this choice is to show the user the accuracy of the two model
            '''
            if not model_trained:
                print("Please train the models first (Menu 4)")
                continue

            trainer.evaluate_random_forest()
            trainer.evaluate_logistic_regression()

        # 6. Interactive Prediction 
        elif choice == "6":
            if not model_trained:
                print("Please train the models first (Menu 4)")
                continue

            trainer.interactive_prediction()

        #  7. Exit 
        elif choice == "7":
            print("Goodbye!")
            break

        # Invalid input 
        else:
            print("Invalid choice, please try again.")

if __name__ == "__main__":
    main()



    


