# Representative error analysis

## syntax_error

- Database: `customers_and_orders`
- Question: What are the order ids and corresponding order dates for orders with a quantity greater than 6 or consisting of more than 3 products?
- Predicted: `SELECT T1.order_id ,  T1.order_date FROM customer_orders AS T1 JOIN order_items AS T2 ON T1.order_id = T2.order_id GROUP BY T1.order_id HAVING count(*)  >  3 UNION SELECT T1.order_id ,  T1.order_date FROM customer_orders AS T1 JOIN order_items AS T2 ON T1.order_id = T2.order_id WHERE sum(T2.order_quantity)  >  6`
- Reference: `SELECT T1.order_date ,  T1.order_id FROM Customer_Orders AS T1 JOIN Order_items AS T2 ON T1.order_id  =  T2.order_id WHERE T2.order_quantity  >  6 UNION SELECT T1.order_date ,  T1.order_id FROM Customer_Orders AS T1 JOIN Order_items AS T2 ON T1.order_id  =  T2.order_id GROUP BY T1.order_id HAVING count(*)  >  3;`
- Error: misuse of aggregate function sum()
- Explanation: `sum()` is used in a `WHERE` clause without grouping; the reference instead tests each item's `order_quantity` and unions that with the grouped item-count condition.

## syntax_error

- Database: `book_1`
- Question: Show all book isbns and the numbers of orders for each.
- Predicted: `SELECT T1.ISBN ,  count(*) FROM books_order AS T1 JOIN order AS T2 ON T1.idorder = T2.idorder GROUP BY T1.isbn`
- Reference: `SELECT isbn ,  count(*) FROM Books_Order GROUP BY isbn`
- Error: near "order": syntax error
- Explanation: the model invented a join to the reserved keyword `order`; the requested count is available directly from `Books_Order` grouped by ISBN.

## unknown_column

- Database: `e_commerce`
- Question: Which orders have at least 2 products on it? List the order id and date.
- Predicted: `SELECT T1.order_id ,  T1.order_date FROM Orders AS T1 JOIN Order_items AS T2 ON T1.order_id = T2.order_id GROUP BY T1.order_id HAVING count(*)  >=  2`
- Reference: `SELECT T1.order_id ,  T1.date_order_placed FROM Orders AS T1 JOIN Order_items AS T2 ON T1.order_id  =  T2.order_id GROUP BY T1.order_id HAVING count(*)  >=  2`
- Error: no such column: T1.order_date
- Explanation: the schema column is `date_order_placed`, but the model substituted the plausible-looking, nonexistent `order_date`.

## unknown_column

- Database: `e_commerce`
- Question: What are the ids and dates of the orders with at least two products?
- Predicted: `SELECT T1.order_id ,  T1.order_date FROM Orders AS T1 JOIN Order_items AS T2 ON T1.order_id = T2.order_id GROUP BY T1.order_id HAVING count(*)  >=  2`
- Reference: `SELECT T1.order_id ,  T1.date_order_placed FROM Orders AS T1 JOIN Order_items AS T2 ON T1.order_id  =  T2.order_id GROUP BY T1.order_id HAVING count(*)  >=  2`
- Error: no such column: T1.order_date
- Explanation: this paraphrase triggers the same schema-grounding error: `order_date` is hallucinated in place of `date_order_placed`.

## unknown_table

- Database: `e_commerce`
- Question: List the id, first name and last name of the customers who both have placed more than 2 orders and have bought at least 3 items.
- Predicted: `SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Customer_orders AS T2 ON T1.customer_id = T2.customer_id GROUP BY T1.customer_id HAVING count(*)  >  2 INTERSECT SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Order_items AS T2 ON T1.customer_id = T2.customer_id GROUP BY T1.customer_id HAVING sum(T2.order_item_quantity)  >=  3`
- Reference: `SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Orders AS T2 ON T1.customer_id  =  T2.customer_id GROUP BY T1.customer_id HAVING count(*)  >  2 INTERSECT SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Orders AS T2 ON T1.customer_id  =  T2.customer_id JOIN Order_items AS T3 ON T2.order_id  =  T3.order_id GROUP BY T1.customer_id HAVING count(*)  >= 3`
- Error: no such table: Customer_orders
- Explanation: the model invented `Customer_orders` and also skipped the required `Orders` bridge between customers and order items.

## unknown_table

- Database: `e_commerce`
- Question: What are the ids, first and last names of the customers who have ordered more than twice and have bought at least 3 items?
- Predicted: `SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Customer_Order_Items AS T2 ON T1.customer_id = T2.customer_id GROUP BY T1.customer_id HAVING count(*)  >  2 INTERSECT SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Order_items AS T2 ON T1.customer_id = T2.customer_id GROUP BY T1.customer_id HAVING count(*)  >=  3`
- Reference: `SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Orders AS T2 ON T1.customer_id  =  T2.customer_id GROUP BY T1.customer_id HAVING count(*)  >  2 INTERSECT SELECT T1.customer_id ,  T1.customer_first_name ,  T1.customer_last_name FROM Customers AS T1 JOIN Orders AS T2 ON T1.customer_id  =  T2.customer_id JOIN Order_items AS T3 ON T2.order_id  =  T3.order_id GROUP BY T1.customer_id HAVING count(*)  >= 3`
- Error: no such table: Customer_Order_Items
- Explanation: `Customer_Order_Items` does not exist; the correct relationship is `Customers → Orders → Order_items`.

## wrong_result

- Database: `e_commerce`
- Question: For every order, how many products does it contain, and what are the orders' statuses and ids?
- Predicted: `SELECT count(*) ,  T1.order_status_code ,  T1.order_id FROM Orders AS T1 JOIN Order_items AS T2 ON T1.order_id = T2.order_id GROUP BY T1.order_id`
- Reference: `SELECT T1.order_id ,  T1.order_status_code ,  count(*) FROM Orders AS T1 JOIN Order_items AS T2 ON T1.order_id  =  T2.order_id GROUP BY T1.order_id`
- Error: result mismatch
- Explanation: the values are right but the selected column order differs from the requested/reference order, so the result tuples do not match.

## wrong_result

- Database: `e_commerce`
- Question: What are the product sizes of the products whose name has the substring 'Dell'?
- Predicted: `SELECT DISTINCT product_size FROM Products WHERE product_name LIKE '%Dell%'`
- Reference: `SELECT product_size FROM Products WHERE product_name LIKE '%Dell%'`
- Error: result mismatch
- Explanation: adding `DISTINCT` removes duplicates that the reference query preserves, changing the result multiset.
