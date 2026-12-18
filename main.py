from pathlib import Path
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
#Import the Multinomial Naive Bayes classifier
from sklearn.naive_bayes import MultinomialNB
#Import the Complement Naive Bayes classifier
from sklearn.naive_bayes import ComplementNB
#Get the CSV file
fichier=Path(__file__).parent / "reviews_5000.csv"
#Read the CSV file and store its content in a DataFrame
df=pd.read_csv(fichier)
#Display the dataset dimensions, first rows and column names
print(df.shape)
print(df.head())
print(df.columns)
print("Dataset shape:",df.shape)
print(df.head())
#Display the number of positive and negative reviews
print(df["label"].value_counts())
#Download tokenizer
nltk.download('punkt_tab')
#Split comments into words
df["tokens"]=df["text"].apply(word_tokenize)
#Display tokens
print(df[["text","tokens"]].head())
#Download English stop words
nltk.download('stopwords')
#Get English stop words
stop_words=set(stopwords.words('english'))
#Keep negation words
negation_words={'not','no','nor','never',"n't"}
stop_words=stop_words-negation_words
#Remove stop words and punctuation
df["tokens_clean"]=df["tokens"].apply(
    lambda tokens:[token.lower() for token in tokens if token.lower() not in stop_words and token not in string.punctuation and token not in ["'m", "'s", "'re", "'ve", "'ll", "'d", "ca", "wo"]])
#Display the cleaned tokens
print(df["tokens_clean"])
#Download WordNet
nltk.download('wordnet')
#Create lemmatizer
lemmatizer=WordNetLemmatizer()
#Apply lemmatization
df["tokens_lemma"] = df["tokens_clean"].apply(lambda words:[lemmatizer.lemmatize(word) for word in words])
#Display the lemmatized tokens
print(df["tokens_lemma"])
#Join words into sentences
df["clean_text"]=df["tokens_lemma"].apply(lambda tokens:" ".join(tokens))
#Display the lemmatized words and the cleaned sentences
print(df[["tokens_lemma", "clean_text"]].head())
#Create TF-IDF vectorizer
#TF(Term Frequency):measures how often a word appears in a comment
#IDF(Inverse Document Frequency):gives more importance to words that are rare across all comments and less importance to common words
#TF-IDF combines TF and IDF to calculate the importance of each word
#Create the TF-IDF vectorizer
vectorizer=TfidfVectorizer(
    ngram_range=(1, 2),# Extract single words (unigrams) and pairs of consecutive words(bigrams)
    max_features=10000# Keep a maximum of 10,000 features in the vocabulary
)
#Learn the vocabulary and calculate TF-IDF values for each comment
#The result is stored as a sparse matrix in CSR format
x=vectorizer.fit_transform(df["clean_text"])
#Display all words and bigrams selected by the vectorizer
print(vectorizer.get_feature_names_out())
#Display the TF-IDF matrix as a dense array
#print(x.toarray())
#Memory Optimization: Convert to CSR format
x=x.tocsr()
#Verify CSR format
print("Matrix type:",type(x))
print("Matrix format:",x.format)
print("Is CSR:",x.format=="csr")
#Display the TF-IDF matrix in CSR format
print(x)
#Extract the sentiment labels
y=df["label"]
#Display the labels
print(y)
#Count the number of comments in each sentiment class
print(y.value_counts())
#Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
# Display the shapes of the resulting datasets
print("X_train:", X_train.shape)
print("X_test:",X_test.shape)
print("y_train:",y_train.shape)
print("y_test:",y_test.shape)
#Test different alpha values
alpha_values=[0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
#Create a MultinomialNB model with alpha = 1.0
model=MultinomialNB(alpha=1.0)
#Test each alpha value using cross-validation
for alpha in alpha_values:
    #Create a temporary model with the current alpha value
    model_test=MultinomialNB(alpha=alpha)
    #Evaluate the model using 5-fold cross-validation
    scores=cross_val_score(model_test,X_train,y_train,cv=5,scoring="accuracy" )

#Display the average accuracy for the current alpha
    print("Alpha:",alpha)
    print("Average Accuracy:",scores.mean())
    print("--------------------")
#Train the model using the training data
model.fit(X_train, y_train)
print("Model trained successfully!")
#Predict the sentiment of the test comments
y_pred=model.predict(X_test)
#Display the predicted sentiments
print("Predicted sentiments:")
print(y_pred)
#Compare the actual sentiments with the predicted sentiments
results=pd.DataFrame({
    "Actual":y_test.values,
    "Predicted":y_pred})
#Display actual and predicted sentiments
print(results)
#Create the ComplementNB model
complement_model=ComplementNB()
#Train the ComplementNB model
complement_model.fit(X_train,y_train)
print("ComplementNB trained successfully!")
#Predict the sentiment using ComplementNB
complement_pred=complement_model.predict(X_test)
#Display the predicted sentiments
print("ComplementNB predictions:")
print(complement_pred)
from sklearn.metrics import accuracy_score
#Calculate MultinomialNB accuracy
accuracy_multi=accuracy_score(y_test, y_pred)
#Calculate ComplementNB accuracy
accuracy_complement=accuracy_score(y_test, complement_pred)
#Display the comparison
print("MultinomialNB Accuracy:",accuracy_multi)
print("ComplementNB Accuracy:",accuracy_complement)
