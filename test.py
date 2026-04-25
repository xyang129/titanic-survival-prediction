'''
Xinyue Yang
CS5001 2025 fall
Final Project Titanic Survival Prediction System test
'''
import unittest
import pandas as pd
from Final_Project_Titanic_Survival_Prediction_System import Explore, Preprocess, Train

class TestTitanicSystem(unittest.TestCase):
    '''
    the purpose of this test is to test if Explore, Preprocess, and Train class can work successfully and 
    if the program can preprocess some edge cases.
    '''
    # basic function test
    def setUp(self):
        '''
        a sample Titanic dataset with 4 passengers with some missing values
        '''
        self.df = pd.DataFrame({
            "PassengerId": [1, 2, 3, 4],
            "Survived": [1, 0, 1, 0],
            "Pclass": [3, 1, 2, 1 ],
            "Name": ["B", "C", "M", "Q"],
            "Sex": ["male", "female", "male", "female"],
            "Age": [22, None, 88, 66],
            "SibSp": [1, 1, 2, 0],
            "Parch": [0, 0, 0, 1],
            "Ticket": ["A/5 21171", "PC 17599", "STON/O2", "3101282" ],
            "Fare": [7.25, None, 10, "99"],
            "Cabin": [None, "C85", "A88", "A66"],
            "Embarked": ["S", None, "Q", "S"]
        })

    def test_explore_basic_info(self):
        '''
        test if Explore class can correctly load and store the DataFrame.
        '''
        explorer = Explore(self.df.copy())
        self.assertEqual(explorer.df.shape, (4, 12))

    def test_preprocess_clean(self):
        '''
        Test if Preprocess.clean() can fill missing values and adds new columns
        '''
        preprocessor = Preprocess(self.df.copy())
        preprocessor.clean()
        df = preprocessor.df
        self.assertFalse(df["Age"].isna().any())
        self.assertFalse(df["Fare"].isna().any())
        self.assertFalse(df["Embarked"].isna().any())
        self.assertIn("Cabin_letter", df.columns)
        self.assertIn("FamilySize", df.columns)
        self.assertIn("IsAlone", df.columns)
        

    def test_train_prepare_and_model(self):
        '''
        Test training of Random Forest and Logistic Regression models.
        Checks if predictions contain only 0 or 1.
        Skips LR if training set contains only one class, nut Random Forest should still train.
        '''
        preprocessor = Preprocess(self.df.copy())
        preprocessor.clean()
        df = preprocessor.df
        
        trainer = Train()
        trainer.prepare_data(df, test_size=0.5)
        trainer.train_random_forest()
        trainer.train_logistic_regression()
        
        preds_rf = trainer.rf_model.predict(trainer.X_val)
        
        
        self.assertTrue(all(p in [0,1] for p in preds_rf))
        

        if trainer.lr_model is not None:
            preds_lr = trainer.lr_model.predict(trainer.X_val)
            self.assertTrue(all(p in [0,1] for p in preds_lr))
        else:
            self.assertIsNone(trainer.lr_model)

    def test_unknown_cabin_letter(self):
        '''
        test if 'Cabin_letter' column defaults to 'U' when Cabin values are None
        '''
        df = self.df.copy()
        df["Cabin"] = None
        preprocessor = Preprocess(df)
        preprocessor.clean()
        self.assertTrue((preprocessor.df["Cabin_letter"] == "U").all())


if __name__ == "__main__":
    unittest.main()