# Disclosure

I used Claude as my agent for this project.

**What the agent did.** It suggested the UCI Bank Marketing dataset after I asked for something that would fit the project rules. It wrote the code and the markdown in model.ipynb, built app.py starting from the Lab 10 app, and wrote first drafts of the model card, data note, verification log and README. It also walked me through setting up GitHub and deploying on Streamlit Cloud.

**What I did.** I picked the decision the model supports and the costs behind the threshold ($5 for a wasted call, $75 for a missed subscriber). I wrote and submitted the checkpoint proposal. I ran the notebook and the app on my own machine and checked that the numbers matched between the notebook, the local app and the deployed app. I set up the repo, uploaded the files and deployed the app. I read through every file and reworded the parts that didn't sound like me.

**Where I overrode it.** When deploying, it suggested shortening the app URL to mgis355-p2-roseamelia. I kept the default Streamlit URL instead.

**Where it was wrong.** Two places. First, in its first version of the notebook all three models shared one preprocessing object, so fitting the time split model quietly changed the encoder inside the random forest I was about to save. The reload check in Step 23 caught it when the saved model refused to score the test set, and the fix was to give each model its own copy. Second, it told me to run the notebook in my Anaconda environment and then had me install Streamlit into my .venv, so the app couldn't find joblib or scikit-learn. I fixed it by installing everything into .venv and retraining the model there so the scikit-learn version matched (1.10.0).

**Number I traced myself.** The 11.7% subscribe rate. I counted the "yes" rows in the raw CSV with Python's csv module instead of pandas and got 5,289 of 45,211.
