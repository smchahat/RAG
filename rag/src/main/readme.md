RAG


Step 1:
have user query

Step 2 :
    Have relevant documents 

    2.1 : Hardecoded  document in dict type
        user question was also provided

    2.2 : Fetch from internet
        use tavily for internet search

    2.3 : use pdf


Step 3: 
    Once the relevant information is collected, embed the the query and information in to floats
    3.2 : Do cosine similarity of those numbers
    3.3 : keep relevant information and drop other docs
    3.4 : Use re-rank to futher find more accurate inforamtion
     
Step 4:
    Pass this curated information along with user query to model and fetch the answer



-----------------------------------------------------
Embedding and Vector database

---------------------------------------------
choose small model for basic query and bigger module for higher thinking

